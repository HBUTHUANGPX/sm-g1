"""Shared complete-trajectory evaluation, reproducible jobs and post-run queue."""
import hashlib
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import torch
import yaml

from supermimic.contracts.execution import validate_robot_contract
from supermimic.contracts.layouts import TrackingTaskSpec
from supermimic.data.motion import MotionLib, MotionParser
from supermimic.evaluation.metrics import validate_results
from supermimic.evaluation.profiles import PROFILES, PROTOCOL_VERSION
from supermimic.evaluation.reporting import write_report
from supermimic.learning.networks.factory import build_policy
from supermimic.learning.utils.checkpoint import Checkpointer
from supermimic.robots.registry import get_robot
from supermimic.runtime.configuration import checkpoint_runtime
from supermimic.runtime.experiments import verify_source as verify_release
from supermimic.runtime.experiments import write_json
from supermimic.runtime.paths import project_root, training_command
from supermimic.runtime.preparation import validate_prepared_inputs

_PREFLIGHT_LOCK = threading.Lock()


def preflight_inputs(saved, data_root, *, robot="g1", motion_file=None, robot_urdf=None, robot_usd=None):
    """Validate preset sources or normalized motion through one policy/contract gate."""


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
        steps = preset.catalog(data_root, spec)
    else:
        raise ValueError("Evaluation requires explicit normalized motion")
    validate_robot_contract(saved, spec, layout, config=cfg, allow_unbound_control=True)
    with torch.random.fork_rng(devices=[]):
        policy = build_policy(run.runner, layout=layout)
        policy.load_state_dict(saved["policy"], strict=True)
    return steps


def evaluation_input_manifest(data_root, *, robot="g1", motion_file=None, robot_urdf=None, robot_usd=None):
    """Identify the consumed catalog/assets independently of training provenance."""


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
            for path in MotionParser.select_paths(yaml.safe_load(catalog.read_text()) or {}, catalog):
                add(path)
        locations = {}
    else:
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







def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_identity(root):
    root = Path(root)
    manifest_path = root / "release-manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        files = manifest["files"]
        if not files or not manifest.get("source_revision"):
            raise ValueError("Incomplete release identity")
        for name, digest in files.items():
            path = (root / name).resolve()
            if not path.is_relative_to(root.resolve()) or sha256(path) != digest:
                raise ValueError(f"Release file mismatch: {name}")
        # Every executed project Python file must belong to the verified release.
        for directory in (root / "src", root / "scripts", root / "mimic_baseline"):
            for path in directory.rglob("*.py"):
                if path.relative_to(root).as_posix() not in files:
                    raise ValueError("Unmanifested Python source in release")
        return {
            "kind": "verified_release",
            "source_revision": manifest["source_revision"],
            "manifest_sha256": sha256(manifest_path),
        }

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Commit source changes before evaluation; dirty provenance is not reproducible")
    return {"kind": "clean_git", "source_revision": git("rev-parse", "HEAD")}


def select_checkpoint(explicit, checkpoint_root):
    if explicit:
        checkpoint = Path(explicit).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        return checkpoint
    if not checkpoint_root:
        raise ValueError("Provide --checkpoint or checkpoint_root in local config")
    root = Path(checkpoint_root).expanduser().resolve()
    candidates = []
    for directory in (root, root / "train"):
        for path in directory.glob("model_*.pt"):
            match = re.fullmatch(r"model_(\d+)\.pt", path.name)
            if match and path.is_file():
                candidates.append((int(match.group(1)), path))
    if not candidates:
        raise ValueError("No model_N.pt checkpoint in checkpoint_root or its train directory")
    latest = max(n for n, _ in candidates)
    matches = [p for n, p in candidates if n == latest]
    if len(matches) != 1:
        raise ValueError("Ambiguous latest checkpoint; specify --checkpoint")
    return matches[0]


def run_job(
    config,
    *,
    checkpoint=None,
    robot=None,
    profile="both",
    execution="grouped",
    scheduling="parallel",
    kinematics_execution="batched",
):

    config_path = Path(config).expanduser().resolve()
    settings = json.loads(config_path.read_text())
    unknown = set(settings) - {
        "data_root",
        "checkpoint_root",
        "output_root",
        "robot",
        "motion_file",
        "robot_urdf",
        "robot_usd",
    }
    if unknown:
        raise ValueError(f"Unknown config keys: {sorted(unknown)}; use the active Python interpreter")

    def resolve(value):
        path = Path(value).expanduser()
        return (config_path.parent / path).resolve() if not path.is_absolute() else path.resolve()

    inputs = {}
    if "robot" in settings or "motion_file" in settings:
        inputs["robot"] = settings.get("robot", "g1")
        for name in ("motion_file", "robot_urdf", "robot_usd"):
            if name in settings:
                inputs[name] = str(resolve(settings[name]))

    if robot is not None:
        if inputs.get("robot", robot) != robot:
            raise ValueError("--robot differs from job configuration")
        inputs["robot"] = robot
    selected = select_checkpoint(
        checkpoint,
        resolve(settings["checkpoint_root"]) if settings.get("checkpoint_root") else None,
    )
    source = source_identity(project_root())
    identity = {
        "robot": inputs.get("robot", "g1"),
        "checkpoint": selected.name,
        "checkpoint_sha256": sha256(selected),
        "source": source,
        "execution": execution,
        "kinematics_execution": kinematics_execution,
        "scheduling": scheduling,
        "profile": profile,
    }
    output = resolve(settings["output_root"]) / (
        datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + selected.stem + "-" + uuid4().hex[:10]
    )
    output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    def status(state, **extra):
        value = {
            **identity,
            "status": state,
            "elapsed_seconds": time.monotonic() - start,
            **extra,
        }
        temporary = output / "status.tmp"
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "status.json")

    status("running")
    print(f"Evaluation output: {output}", flush=True)
    try:
        result = evaluate(
            selected,
            resolve(settings["data_root"]),
            output / "evaluation" if profile == "both" else output / "evaluation" / profile,
            profile=profile,
            execution=execution,
            scheduling=scheduling,
            kinematics_execution=kinematics_execution,
            **inputs,
        )
        if sha256(selected) != identity["checkpoint_sha256"] or source_identity(project_root()) != source:
            raise ValueError("Checkpoint or source changed during evaluation")
        identity["input_manifest"] = result.get("input_manifest")
        results = result["profiles"] if profile == "both" else {profile: result}
        identity["evaluation_wall_seconds"] = time.monotonic() - start
        identity["profile_elapsed_seconds"] = {
            name: summary.get("elapsed_seconds") for name, summary in results.items()
        }
        write_report(output, results, identity)
        status("complete")
        print((output / "report.md").read_text(), flush=True)
    except BaseException as error:
        status("failed", error=str(error))
        raise
    return output







def _load_checkpoint(path):

    return Checkpointer.load(path, map_location="cpu")


def run_queue(
    wait_run,
    expected_training_revision,
    source_revision,
    target_iteration,
    data_root,
    output,
    *,
    robot="g1",
    motion_file=None,
    robot_urdf=None,
    robot_usd=None,
    timeout=48 * 3600,
    poll=60,
    sleep=time.sleep,
    clock=time.monotonic,
    verify_source=verify_release,
    load_checkpoint=_load_checkpoint,
    evaluator=None,
):
    """Read-only wait on the old run; own output and fresh release remain separate."""
    for revision in (expected_training_revision, source_revision):
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Expected full Git source revision")
    if target_iteration < 1 or timeout <= 0 or poll <= 0:
        raise ValueError("Iteration, timeout and poll must be positive")
    wait_run, data_root, output = (Path(p).resolve() for p in (wait_run, data_root, output))
    if output == wait_run or output.is_relative_to(wait_run):
        raise ValueError("Queue output must be separate from the active run")
    output.mkdir(parents=True, exist_ok=False)
    state = dict(
        phase="waiting",
        source_revision=source_revision,
        expected_training_revision=expected_training_revision,
        target_iteration=target_iteration,
        profile="both",
    )

    def record(phase, **values):
        state.update(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat(), **values)
        write_json(output / "status.json", state)

    started = clock()
    try:
        verify_source(source_revision)
        record("waiting")
        while True:
            if clock() - started >= timeout:
                raise TimeoutError("Timed out waiting for training and its existing evaluation")
            status_path = wait_run / "status.json"
            if status_path.exists():
                status = json.loads(status_path.read_text(encoding="utf-8"))
                if status.get("source_revision") != expected_training_revision:
                    raise ValueError("Training source revision mismatch")
                if status.get("target_iteration") != target_iteration:
                    raise ValueError("Training target iteration mismatch")
                phase = status.get("phase", "")
                if "failed" in phase:
                    raise ValueError(f"Upstream run failed: {phase}")
                if phase == "complete":
                    break
                if phase not in {"training", "evaluating"}:
                    raise ValueError(f"Unexpected upstream phase: {phase}")
            sleep(min(poll, max(0, timeout - (clock() - started))))
        if status.get("checkpoint_iteration") != target_iteration:
            raise ValueError("Completed checkpoint iteration mismatch")
        checkpoint = wait_run / "train" / f"model_{target_iteration}.pt"
        with checkpoint.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != status.get("checkpoint_sha256"):
            raise ValueError("Completed checkpoint digest mismatch")
        saved = load_checkpoint(checkpoint)
        if saved.get("iteration") != target_iteration or saved.get("format") != "supermimic-" + robot.replace("_", "-") + "-v1":
            raise ValueError("Checkpoint payload iteration/format mismatch")
        del saved
        verify_source(source_revision)
        record(
            "evaluating",
            checkpoint_sha256=digest,
            checkpoint_iteration=target_iteration,
        )
        if evaluator is None:
            evaluator = evaluate
        inputs = {name: value for name, value in dict(motion_file=motion_file, robot_urdf=robot_urdf, robot_usd=robot_usd).items() if value is not None}
        if robot != "g1" or inputs:
            inputs["robot"] = robot
        result = evaluator(checkpoint, data_root, output / "evaluation", profile="both", **inputs)
        write_json(output / "result.json", result)
        record("complete")
        return state
    except BaseException as error:
        record("failed", error=str(error))
        raise
