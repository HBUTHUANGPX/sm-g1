"""Run a pinned Newton recovery experiment, then evaluate its complete motion catalog."""

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from supermimic.runtime.paths import project_root, training_command

PROJECT_ROOT = None


def verify_source(source_revision):
    source_root = PROJECT_ROOT or project_root()
    manifest = json.loads((source_root / "release-manifest.json").read_text(encoding="utf-8"))
    if manifest["source_revision"] != source_revision or not manifest["files"]:
        raise ValueError("Deployment manifest revision mismatch")
    for name, expected in manifest["files"].items():
        path = (source_root / name).resolve()
        if not path.is_relative_to(source_root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Deployed source differs from release manifest: {name}")
    return manifest


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def resume_metadata(checkpoint, num_envs, target_iteration, robot="g1"):
    """Validate a recovery continuation and bind its input artifact by digest."""
    import torch

    from supermimic.learning.utils.checkpoint import Checkpointer

    saved = Checkpointer.load(checkpoint, map_location="cpu")
    cfg = saved.get("config", {})
    if not (
        saved.get("format") == "supermimic-" + robot.replace("_", "-") + "-v1"
        and 0 <= saved.get("iteration", -1) < target_iteration
        and cfg.get("robot_name") == robot
        and not cfg.get("perception", False)
        and cfg.get("recovery_enabled")
        and cfg.get("self_collisions")
        and cfg.get("actuator_type") == "delayed_pd"
        and cfg.get("max_delay") == 4
        and cfg.get("num_envs") == num_envs
        and saved.get("provenance", {}).get("backend") == "newton"
    ):
        raise ValueError("Resume checkpoint does not match the requested recovery continuation")
    for key in ("wm", "policy", "critic"):
        if not saved.get(key) or not all(torch.isfinite(v).all() for v in saved[key].values()):
            raise ValueError("Missing or nonfinite resume model parameters")
    for key in ("opt_wm", "opt_policy", "opt_critic"):
        if not saved.get(key, {}).get("state") or not saved[key].get("param_groups"):
            raise ValueError("Resume checkpoint is missing optimizer state")
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "checkpoint": str(checkpoint),
        "iteration": saved["iteration"],
        "sha256": digest,
    }


def run_experiment(data_root, run_dir, num_envs, iterations, source_revision, resume=None, robot="g1", motion_file=None, robot_urdf=None, robot_usd=None):
    import torch

    data_root, run_dir = Path(data_root).resolve(), Path(run_dir).resolve()
    from supermimic.robots.registry import _resolve, get_robot
    preset = get_robot(robot)
    if motion_file is None and preset.catalog_factory:
        names = set(_resolve(preset.catalog_factory)(data_root, preset.specification()))
    elif motion_file is not None:
        from types import SimpleNamespace

        from supermimic.data.motion import MotionLib
        from supermimic.runtime.preparation import validate_prepared_inputs

        validate_prepared_inputs(SimpleNamespace(robot=robot, motion_file=motion_file), [motion_file], robot_urdf, robot_usd)
        motion = MotionLib.from_yaml(motion_file, preset.kinematics(robot_urdf, "cpu"), "cpu")
        names = set(motion.names)
        if len(names) != len(motion.names):
            raise ValueError("Experiment clip names must be unique")
    else:
        raise ValueError("Experiment requires explicit normalized motion, URDF and USD for this robot")
    if num_envs < 1 or iterations < 1:
        raise ValueError("num_envs and iterations must be positive")
    if len(source_revision) != 40 or any(c not in "0123456789abcdef" for c in source_revision):
        raise ValueError("source_revision must be a full Git SHA")
    manifest = verify_source(source_revision)
    resume = Path(resume).resolve() if resume is not None else None
    lineage = resume_metadata(resume, num_envs, iterations, robot) if resume else None
    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = run_dir / "train" / f"model_{iterations}.pt"
    common = [*training_command(), "--robot", robot, "--data-root", str(data_root)]
    for name, value in (("motion-file", motion_file), ("robot-urdf", robot_urdf), ("robot-usd", robot_usd)):
        if value is not None:
            common += ["--" + name, str(value)]
    train = common + [
        "--mode",
        "train",
        "--backend",
        "newton",
        "--recovery",
        "--actuator-type",
        "delayed_pd",
        "--max-delay",
        "4",
        "--num-envs",
        str(num_envs),
        "--iterations",
        str(iterations),
        "--save-every",
        "100",
        "--log-every",
        "10",
        "--log-dir",
        str(run_dir / "train"),
    ]
    if resume is not None:
        train += ["--resume", str(resume)]
    evaluate = common + [
        "--mode",
        "evaluate",
        "--resume",
        str(checkpoint),
        "--log-dir",
        str(run_dir / "evaluate"),
    ]
    write_json(
        run_dir / "experiment.json",
        dict(
            source_revision=source_revision,
            robot=robot,
            num_envs=num_envs,
            iterations=iterations,
            train_command=train,
            evaluate_command=evaluate,
            expected_clips=sorted(names),
            source_files=manifest["files"],
            resume=lineage,
        ),
    )
    phase = "training"
    status = {
        "phase": phase,
        "target_iteration": iterations,
        "source_revision": source_revision,
        "start_iteration": lineage["iteration"] if lineage else 0,
        "resume_sha256": lineage["sha256"] if lineage else None,
    }
    try:
        for command, phase in [(train, "training"), (evaluate, "evaluating")]:
            verify_source(source_revision)
            if phase == "training" and resume is not None:
                with resume.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != lineage["sha256"]:
                        raise ValueError("Resume checkpoint changed after preflight")
            status.update(phase=phase, updated_utc=datetime.now(timezone.utc).isoformat())
            write_json(run_dir / "status.json", status)
            with (run_dir / f"{phase}.log").open("w", encoding="utf-8") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            if phase == "training":
                from supermimic.learning.utils.checkpoint import Checkpointer

                saved = Checkpointer.load(checkpoint, map_location="cpu")
                if saved["iteration"] != iterations or saved["format"] != "supermimic-" + robot.replace("_", "-") + "-v1":
                    raise ValueError("Final checkpoint iteration/format mismatch")
                cfg = saved["config"]
                if not (
                    cfg["recovery_enabled"]
                    and cfg["self_collisions"]
                    and cfg["actuator_type"] == "delayed_pd"
                    and cfg["max_delay"] == 4
                    and cfg["num_envs"] == num_envs
                    and saved["provenance"]["backend"] == "newton"
                ):
                    raise ValueError("Final checkpoint does not match the requested recovery experiment")
                if not all(torch.isfinite(v).all() for key in ("wm", "policy", "critic") for v in saved[key].values()):
                    raise ValueError("Nonfinite final model parameters")
                del saved
                with checkpoint.open("rb") as handle:
                    status["checkpoint_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
                status["checkpoint_iteration"] = iterations
        rows = json.loads((run_dir / "evaluate/perclip.json").read_text(encoding="utf-8"))["clips"]
        if len(rows) != len(names) or {r["name"] for r in rows} != names:
            raise ValueError("Evaluation did not produce exactly the source catalog")
        status.update(
            phase="complete",
            evaluated_clips=len(names),
            completed_clips=sum(bool(r["completed"]) for r in rows),
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(run_dir / "status.json", status)
        return status
    except BaseException as error:
        status.update(
            phase=f"{phase}_failed",
            error=str(error),
            updated_utc=datetime.now(timezone.utc).isoformat(),
        )
        write_json(run_dir / "status.json", status)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="g1")
    for name in ("motion-file", "robot-urdf", "robot-usd"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Continue a saved recovery checkpoint to the absolute iteration target",
    )
    args = parser.parse_args(argv)
    print(json.dumps(run_experiment(**vars(args))))
