"""Evaluate a ManagerBased G1 checkpoint on exactly all 40 LAFAN1 clips."""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..evaluation.profiles import PROFILES, PROTOCOL_VERSION
from ..runtime.paths import training_entry

_PREFLIGHT_LOCK = threading.Lock()


def validate_results(payload, expected_names, *, profile="strict", expected_steps=None):
    if profile not in PROFILES:
        raise ValueError(f"Unknown evaluation profile: {profile}")
    rows = payload["clips"]
    if (not expected_names or len(set(expected_names)) != len(expected_names)
            or len(rows) != len(expected_names) or {r["name"] for r in rows} != set(expected_names)):
        raise ValueError("Evaluation must contain exactly every source clip once")
    for row in rows:
        if any(
            isinstance(v, (int, float)) and not math.isfinite(v) for v in row.values()
        ):
            raise ValueError(f"Nonfinite evaluation metrics: {row['name']}")
    if profile == "full_clean":
        if expected_steps is None or set(expected_steps) != set(expected_names):
            raise ValueError(
                "Clean evaluation requires original source trajectory lengths"
            )
        for row in rows:
            expected = expected_steps[row["name"]]
            if (
                row.get("steps") != expected
                or row.get("full_clip_frames") != expected + 1
                or row.get("terminated") is not False
                or row.get("covered_to_end") is not True
                or "tracking_success" not in row
                or row["tracking_success"] is not None
            ):
                raise ValueError(
                    f"Invalid full-clean trajectory coverage: {row['name']}"
                )
        return {
            "clips": len(rows),
            "covered_clips": len(rows),
            "coverage_rate": 1.0,
            "tracking_success": None,
            "full_trajectory_is_tracking_success": False,
            "mean_normalized_return": sum(r["normalized_return"] for r in rows)
            / len(rows),
        }
    return {
        "clips": len(rows),
        "completed": sum(bool(r["completed"]) for r in rows),
        "completion_rate": sum(bool(r["completed"]) for r in rows) / len(rows),
        "mean_normalized_return": sum(r["normalized_return"] for r in rows) / len(rows),
        "failed_clips": [r["name"] for r in rows if not r["completed"]],
    }


def preflight_inputs(saved, data_root):
    """CPU validation of source data, required assets and strict policy ABI."""
    import numpy as np
    import torch

    from ..learning.config import TrainingConfig
    from ..learning.modules.policy import Policy
    from ..runtime.configuration import resolve_backend, restore_run_config

    values, small = restore_run_config(saved, {"device": "cpu"})
    cfg = TrainingConfig(**values)
    cfg.validate()
    resolve_backend(None, saved)
    from ..robots.registry import get_robot
    from ..contracts.layouts import TrackingTaskSpec
    from mimic_baseline.tasks.supermimic.contracts.execution import validate_robot_contract
    if cfg.robot_name != "g1":
        raise ValueError("This fixed LAFAN1 job requires the G1 preset; use the generic training/evaluation CLI for other robots")
    spec, layout = TrackingTaskSpec(cfg.goal_joint_names, cfg.tracked_body_names).bind(get_robot('g1').specification(cfg))
    validate_robot_contract(saved, spec, layout, config=cfg, allow_unbound_control=True)
    with torch.random.fork_rng(devices=[]):
        kwargs = {"hidden": (64, 64)} if small else {}
        policy = Policy(
            layout.obs_dim,
            layout.goal_width(cfg.goal_mode) * cfg.goal_frames,
            hist=cfg.hist,
            layout=layout,
            actor_relative_orientation=cfg.actor_relative_orientation,
            **kwargs,
        )
        from ..learning.config.networks import checkpoint_action_limit
        policy.action_limit = checkpoint_action_limit(saved)
        policy.load_state_dict(saved["policy"], strict=True)
    for relative in (
        "g1_description/g1_29dof_rev_1_0.urdf",
        "g1_usd/g1_29dof/g1_29dof.usda",
        "ground/default_ground_plane.usda",
    ):
        asset = data_root / relative
        if not asset.is_file() or asset.stat().st_size == 0:
            raise ValueError(f"Missing or empty required asset: {relative}")
    expected_steps = {}
    for source in sorted((data_root / "lafan1_g1").glob("*.csv")):
        raw = np.loadtxt(source, delimiter=",", dtype=np.float64)
        if (
            raw.ndim != 2
            or raw.shape[1] != 36
            or raw.shape[0] < 2
            or not np.isfinite(raw).all()
        ):
            raise ValueError(f"Expected finite [T>=2,36] G1 LAFAN1 CSV: {source.name}")
        if (np.linalg.norm(raw[:, 3:7], axis=1) < 1e-8).any():
            raise ValueError(f"Zero root quaternion: {source.name}")
        # Same original 30 Hz -> 50 Hz endpoint convention as convert_clip.
        expected_steps[source.stem] = int(np.floor((len(raw) - 1) / 30 / 0.02 + 1e-9))
    return expected_steps


def preflight_normalized(saved, data_root, *, robot, motion_file, robot_urdf, robot_usd):
    """Validate arbitrary registered morphology without changing rollout protocol."""
    from types import SimpleNamespace
    import torch
    from ..learning.config import TrainingConfig
    from ..learning.modules.policy import Policy
    from ..data.motion import MotionLib
    from ..robots.registry import get_robot
    from ..runtime.configuration import restore_run_config, resolve_backend
    from mimic_baseline.tasks.supermimic.contracts.execution import validate_robot_contract
    from mimic_baseline.tasks.supermimic.runtime.preparation import validate_prepared_inputs
    if not all((motion_file, robot_urdf, robot_usd)):
        raise ValueError("Generic evaluation requires normalized motion, URDF and USD")
    values, small = restore_run_config(saved, {"device": "cpu"})
    cfg=TrainingConfig(**values); cfg.validate()
    if cfg.robot_name != robot:
        raise ValueError("Requested robot differs from checkpoint")
    resolve_backend(None,saved)
    args=SimpleNamespace(**{**vars(cfg),"robot":robot,"motion_file":motion_file})
    validate_prepared_inputs(args,[Path(motion_file)],robot_urdf,robot_usd)
    ground=Path(data_root)/"ground/default_ground_plane.usda"
    if not ground.is_file() or not ground.stat().st_size:
        raise ValueError("Missing or empty ground asset")
    kin=get_robot(robot).kinematics(robot_urdf,"cpu",cfg=cfg)
    motion=MotionLib.from_yaml(motion_file,kin,"cpu")
    if len(set(motion.names)) != len(motion.names):
        raise ValueError("Evaluation clip names must be unique")
    validate_robot_contract(saved,kin.spec,motion.layout,config=cfg,allow_unbound_control=True)
    with torch.random.fork_rng(devices=[]):
        kwargs={"hidden":(64,64)} if small else {}
        policy=Policy(motion.layout.obs_dim,motion.layout.goal_width(cfg.goal_mode)*cfg.goal_frames,
            hist=cfg.hist,layout=motion.layout,actor_relative_orientation=cfg.actor_relative_orientation,**kwargs)
        from ..learning.config.networks import checkpoint_action_limit
        policy.action_limit = checkpoint_action_limit(saved)
        policy.load_state_dict(saved["policy"],strict=True)
    return dict(zip(motion.names,(motion.original_clip_len-1).tolist()))


def evaluation_input_manifest(data_root, *, robot="g1", motion_file=None, robot_urdf=None, robot_usd=None):
    """Identify the consumed catalog/assets independently of training provenance."""
    from ..data.motion import _select_motion_paths
    import yaml
    files=set()
    def add(path):
        path=Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Missing evaluation input: {path}")
        files.add(path)
    def tree(directory):
        directory=Path(directory)
        if directory.is_dir():
            for path in directory.rglob("*"):
                if path.is_file(): files.add(path.resolve())
    data_root=Path(data_root)
    if motion_file is not None:
        catalog=Path(motion_file).expanduser().resolve()
        add(catalog)
        if catalog.suffix.lower()!=".npz":
            for path in _select_motion_paths(yaml.safe_load(catalog.read_text()) or {},catalog):
                add(path)
        if not robot_urdf or not robot_usd:
            raise ValueError("Explicit evaluation data requires URDF and USD")
        add(robot_urdf);add(robot_usd)
        # Include referenced USD layers/meshes, not just the tiny root layer.
        tree(Path(robot_usd).parent)
        for mesh in __import__("xml.etree.ElementTree",fromlist=["parse"]).parse(robot_urdf).getroot().iter("mesh"):
            name=mesh.get("filename","")
            if name and not name.startswith("package://"):
                add(Path(robot_urdf).parent/name)
    else:
        for path in (data_root/"lafan1_g1").glob("*.csv"): add(path)
        tree(data_root/"g1_description");tree(data_root/"g1_usd")
    tree(data_root/"ground")
    hashes={}
    for path in sorted(files):
        digest=hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda:stream.read(1024*1024),b""): digest.update(block)
        hashes[str(path)]=digest.hexdigest()
    return {"files":hashes,"sha256":hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()}


def evaluate(
    checkpoint,
    data_root,
    output,
    *,
    dry_run=False,
    profile="strict",
    execution="reference",
    scheduling="sequential",
    kinematics_execution="reference",
    robot="g1", motion_file=None, robot_urdf=None, robot_usd=None,
):
    if kinematics_execution not in ("reference", "batched"):
        raise ValueError("Unknown kinematics execution mode")
    generic = robot != "g1" or motion_file is not None
    inputs = dict(robot=robot, motion_file=motion_file, robot_urdf=robot_urdf, robot_usd=robot_usd)
    started = time.perf_counter()
    if scheduling not in ("sequential", "parallel"):
        raise ValueError("Unknown evaluation scheduling mode")
    if execution not in ("reference", "grouped"):
        raise ValueError("Unknown evaluation execution mode")
    import torch

    checkpoint, data_root, output = (
        Path(p).resolve() for p in (checkpoint, data_root, output)
    )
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
                futures = {
                    selected: pool.submit(run_profile, selected)
                    for selected in PROFILES
                }
                results = {
                    selected: future.result() for selected, future in futures.items()
                }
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
    names = sorted(p.stem for p in (data_root / "lafan1_g1").glob("*.csv"))
    if not generic and len(names) != 40:
        raise ValueError("Expected exactly 40 LAFAN1 source clips")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (
        saved.get("format") != "supermimic-" + robot.replace("_", "-") + "-v1"
        or saved["config"].get("robot_name") != robot
    ):
        raise ValueError("Expected an original ManagerBased checkpoint for the requested robot")
    if not saved.get("policy") or not all(
        torch.isfinite(v).all() for v in saved["policy"].values()
    ):
        raise ValueError("Missing or nonfinite policy parameters")
    if execution == "grouped" and saved["config"].get("actuator_type") != "delayed_pd":
        raise ValueError(
            "Grouped evaluation requires delayed_pd; use reference for other actuators"
        )
    # Policy construction temporarily forks CPU RNG state; serialize this small
    # preflight section, while simulator subprocesses remain independent.
    with _PREFLIGHT_LOCK:
        expected_steps = (preflight_normalized(saved, data_root, **inputs) if generic
                          else preflight_inputs(saved, data_root))
    if generic:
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
            "max_delay": 0
            if profile == "full_clean"
            else saved["config"].get("max_delay"),
        },
        "seed": saved["config"].get("seed", 0),
    }
    del saved
    command = [
        sys.executable,
        "-u",
        str(training_entry()),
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
        "--evaluation-profile",
        profile,
    ]
    if generic:
        command.extend(["--robot", robot, "--motion-file", str(motion_file),
                        "--robot-urdf", str(robot_urdf), "--robot-usd", str(robot_usd)])
    if dry_run:
        return {"preflight_passed": True, "command": command, **metadata}
    output.mkdir(parents=True, exist_ok=False)
    (output / "evaluation_manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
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
                                json.dumps(
                                    {"profile": profile, "progress": json.loads(value)}
                                ),
                                flush=True,
                            )
                            previous = value
                    except (OSError, ValueError):
                        pass

        watcher = threading.Thread(target=show_progress, daemon=True)
        watcher.start()
        try:
            with (output / "evaluation.log").open("w", encoding="utf-8") as log:
                subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, check=True
                )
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
        (output / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        return summary
    except BaseException as error:
        (output / "failure.json").write_text(
            json.dumps({"error": str(error)}, indent=2), encoding="utf-8"
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kinematics-execution", choices=("reference", "batched"), default="reference")
    parser.add_argument(
        "--execution", choices=["reference", "grouped"], default="reference"
    )
    parser.add_argument(
        "--scheduling", choices=["sequential", "parallel"], default="sequential"
    )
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
    print(json.dumps(evaluate(**vars(parser.parse_args())), indent=2))
