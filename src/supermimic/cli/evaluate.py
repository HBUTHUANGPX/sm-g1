"""Evaluate complete original trajectories using a registered robot preset."""

import argparse
import hashlib
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from supermimic.evaluation.metrics import validate_results as validate_results
from supermimic.evaluation.profiles import PROFILES, PROTOCOL_VERSION
from supermimic.learning.utils.checkpoint import Checkpointer
from supermimic.runtime.paths import training_command

_PREFLIGHT_LOCK = threading.Lock()


def preflight_inputs(saved, data_root, *, robot="g1", motion_file=None, robot_urdf=None, robot_usd=None):
    """Validate preset sources or normalized motion through one policy/contract gate."""
    import torch

    from supermimic.contracts.execution import validate_robot_contract
    from supermimic.contracts.layouts import TrackingTaskSpec
    from supermimic.data.motion import MotionLib
    from supermimic.learning.networks.factory import build_policy
    from supermimic.robots.registry import _resolve, get_robot
    from supermimic.runtime.configuration import checkpoint_runtime
    from supermimic.runtime.preparation import validate_prepared_inputs

    saved = Checkpointer.load(saved)
    run = checkpoint_runtime(saved, "cpu")
    cfg = run.contract_settings()
    if cfg.robot_name != robot:
        raise ValueError("Requested robot differs from checkpoint")
    preset = get_robot(robot)
    locations = preset.resources(data_root) if motion_file is None else {}
    urdf, usd = robot_urdf or locations.get("urdf"), robot_usd or locations.get("usd")
    if not urdf or not usd:
        raise ValueError("Evaluation requires explicit URDF and USD asset paths")
    for path in (Path(urdf), Path(usd), Path(data_root) / "ground/default_ground_plane.usda"):
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing or empty required asset: {path.name}")
    spec, layout = TrackingTaskSpec(cfg.goal_joint_names, cfg.tracked_body_names).bind(preset.specification(cfg))
    if motion_file is not None:
        args = SimpleNamespace(robot=robot, motion_file=motion_file, goal_joint_names=cfg.goal_joint_names, tracked_body_names=cfg.tracked_body_names)
        validate_prepared_inputs(args, [Path(motion_file)], urdf, usd)
        kin = preset.kinematics(urdf, "cpu", cfg=cfg)
        motion = MotionLib.from_yaml(motion_file, kin, "cpu")
        if len(set(motion.names)) != len(motion.names):
            raise ValueError("Evaluation clip names must be unique")
        spec, layout = kin.spec, motion.layout
        steps = dict(zip(motion.names, (motion.original_clip_len - 1).tolist()))
    elif preset.catalog_factory is not None:
        steps = _resolve(preset.catalog_factory)(data_root, spec)
    else:
        raise ValueError("Evaluation requires explicit normalized motion")
    validate_robot_contract(saved, spec, layout, config=cfg, allow_unbound_control=True)
    with torch.random.fork_rng(devices=[]):
        policy = build_policy(run.runner, layout=layout)
        policy.load_state_dict(saved["policy"], strict=True)
    return steps


def evaluation_input_manifest(data_root, *, robot="g1", motion_file=None, robot_urdf=None, robot_usd=None):
    """Identify the consumed catalog/assets independently of training provenance."""
    import yaml

    from supermimic.data.motion import _select_motion_paths

    files = set()

    def add(path):
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Missing evaluation input: {path}")
        files.add(path)

    def tree(directory):
        directory = Path(directory)
        if directory.is_dir():
            for path in directory.rglob("*"):
                if path.is_file():
                    files.add(path.resolve())

    data_root = Path(data_root)
    if motion_file is not None:
        catalog = Path(motion_file).expanduser().resolve()
        add(catalog)
        if catalog.suffix.lower() != ".npz":
            for path in _select_motion_paths(yaml.safe_load(catalog.read_text()) or {}, catalog):
                add(path)
        locations = {}
    else:
        from supermimic.robots.registry import get_robot
        locations = get_robot(robot).resources(data_root)
        source_directory = locations.get("source_directory")
        if source_directory is not None:
            for path in source_directory.glob("*.csv"):
                add(path)
    urdf, usd = robot_urdf or locations.get("urdf"), robot_usd or locations.get("usd")
    if not urdf or not usd:
        raise ValueError("Evaluation requires URDF and USD asset paths")
    add(urdf)
    add(usd)
    # Include referenced USD layers/meshes, not just the tiny root layer.
    tree(Path(usd).parent)
    if motion_file is None and robot_urdf is None:
        tree(Path(urdf).parent)
    else:
        for mesh in __import__("xml.etree.ElementTree", fromlist=["parse"]).parse(urdf).getroot().iter("mesh"):
            name = mesh.get("filename", "")
            if name and not name.startswith("package://"):
                add(Path(urdf).parent / name)
    tree(data_root / "ground")
    hashes = {}
    for path in sorted(files):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        hashes[str(path)] = digest.hexdigest()
    return {"files": hashes, "sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}


def evaluate(
    checkpoint,
    data_root,
    output,
    *,
    dry_run=False,
    profile="strict",
    execution="grouped",
    scheduling="sequential",
    kinematics_execution="reference",
    robot="g1",
    motion_file=None,
    robot_urdf=None,
    robot_usd=None,
):
    if kinematics_execution not in ("reference", "batched"):
        raise ValueError("Unknown kinematics execution mode")
    inputs = dict(robot=robot, motion_file=motion_file, robot_urdf=robot_urdf, robot_usd=robot_usd)
    started = time.perf_counter()
    if scheduling not in ("sequential", "parallel"):
        raise ValueError("Unknown evaluation scheduling mode")
    if execution != "grouped":
        raise ValueError("Unknown evaluation execution mode")
    import torch

    checkpoint, data_root, output = (Path(p).resolve() for p in (checkpoint, data_root, output))
    if profile not in (*PROFILES, "both"):
        raise ValueError(f"Unknown evaluation profile: {profile}")
    if output.exists():
        raise FileExistsError(f"Refusing to reuse evaluation output: {output}")
    input_identity = evaluation_input_manifest(data_root, **inputs)
    if profile == "both":

        def run_profile(selected):
            return evaluate(
                checkpoint,
                data_root,
                output / selected,
                dry_run=dry_run,
                profile=selected,
                execution=execution,
                scheduling=scheduling,
                kinematics_execution=kinematics_execution,
                **inputs,
            )

        if scheduling == "parallel":
            # Each worker launches its own simulator process and owns one directory.
            # The context joins every running worker even if one profile fails: a
            # failed job is never returned while a sibling still writes artifacts.
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = {selected: pool.submit(run_profile, selected) for selected in PROFILES}
                results = {selected: future.result() for selected, future in futures.items()}
        else:
            results = {selected: run_profile(selected) for selected in PROFILES}
        if evaluation_input_manifest(data_root, **inputs) != input_identity:
            raise ValueError("Evaluation inputs changed across profiles")
        return {
            "input_manifest": input_identity,
            "profile": "both",
            "scheduling": scheduling,
            "protocol_version": PROTOCOL_VERSION,
            "profiles": results,
            "elapsed_seconds": time.perf_counter() - started,
        }
    saved = Checkpointer.load(checkpoint, map_location="cpu")
    if (
        saved.get("format") != "supermimic-" + robot.replace("_", "-") + "-v1"
        or saved["config"].get("robot_name") != robot
    ):
        raise ValueError("Expected an original ManagerBased checkpoint for the requested robot")
    if not saved.get("policy") or not all(torch.isfinite(v).all() for v in saved["policy"].values()):
        raise ValueError("Missing or nonfinite policy parameters")
    if execution == "grouped" and saved["config"].get("actuator_type") != "delayed_pd":
        raise ValueError("Grouped evaluation requires delayed_pd; this controller is outside the supported evaluation preset")
    # Policy construction temporarily forks CPU RNG state; serialize this small
    # preflight section, while simulator subprocesses remain independent.
    with _PREFLIGHT_LOCK:
        expected_steps = preflight_inputs(saved, data_root, **inputs)
    names = sorted(expected_steps)
    metadata = {
        "input_manifest": input_identity,
        "robot": robot,
        "checkpoint": checkpoint.name,
        "checkpoint_iteration": saved["iteration"],
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "backend": saved.get("provenance", {}).get("backend", "ovphysx"),
        "expected_clips": names,
        "profile": profile,
        "execution": execution,
        "kinematics_execution": kinematics_execution,
        "scheduling": scheduling,
        "protocol_version": PROTOCOL_VERSION,
        "protocol": (
            "native tracking failure termination; original unpadded clip lengths"
            if profile == "strict"
            else "full original trajectories; termination and random actuator delay disabled; coverage is not tracking success"
        ),
        "expected_steps": expected_steps,
        "recovery_enabled": saved["config"].get("recovery_enabled", False),
        "action_delay": {
            "actuator_type": saved["config"].get("actuator_type"),
            "max_delay": 0 if profile == "full_clean" else saved["config"].get("max_delay"),
        },
        "seed": saved["config"].get("seed", 0),
    }
    del saved
    command = [
        *training_command(),
        "--mode",
        "evaluate",
        "--resume",
        str(checkpoint),
        "--data-root",
        str(data_root),
        "--log-dir",
        str(output),
        "--evaluation-execution",
        execution,
        "--kinematics-execution",
        kinematics_execution,
    ]
    command += ["--robot", robot]
    for name, value in (("motion-file", motion_file), ("robot-urdf", robot_urdf), ("robot-usd", robot_usd)):
        if value is not None:
            command += ["--" + name, str(value)]
    command += ["--evaluation-profile", profile]
    if dry_run:
        return {"preflight_passed": True, "command": command, **metadata}
    output.mkdir(parents=True, exist_ok=False)
    (output / "evaluation_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    try:
        stop = threading.Event()

        def show_progress():
            previous = None
            while not stop.wait(1.0):
                path = output / "progress.json"
                if path.exists():
                    try:
                        value = path.read_text(encoding="utf-8")
                        if value != previous:
                            print(
                                json.dumps({"profile": profile, "progress": json.loads(value)}),
                                flush=True,
                            )
                            previous = value
                    except (OSError, ValueError):
                        pass

        watcher = threading.Thread(target=show_progress, daemon=True)
        watcher.start()
        try:
            with (output / "evaluation.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        finally:
            stop.set()
            watcher.join()
        if evaluation_input_manifest(data_root, **inputs) != input_identity:
            raise ValueError("Evaluation inputs changed during rollout")
        summary = validate_results(
            json.loads((output / "perclip.json").read_text(encoding="utf-8")),
            names,
            profile=profile,
            expected_steps=expected_steps,
        )
        summary.update(metadata)
        summary["elapsed_seconds"] = time.perf_counter() - started
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    except BaseException as error:
        (output / "failure.json").write_text(json.dumps({"error": str(error)}, indent=2), encoding="utf-8")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kinematics-execution", choices=("reference", "batched"), default="reference")
    parser.add_argument("--execution", choices=["grouped"], default="grouped")
    parser.add_argument("--scheduling", choices=["sequential", "parallel"], default="sequential")
    parser.add_argument("--robot", default="g1")
    for name in ("motion-file", "robot-urdf", "robot-usd"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--profile",
        choices=(*PROFILES, "both"),
        default="strict",
        help="Strict tracking or full clean trajectory coverage; both uses the selected scheduling mode",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate checkpoint and data without launching the simulator",
    )
    print(json.dumps(evaluate(**vars(parser.parse_args(argv))), indent=2))
