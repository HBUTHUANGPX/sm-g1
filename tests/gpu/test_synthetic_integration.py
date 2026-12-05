"""Opt-in real Newton acceptance through public CLI and original Trainer."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = os.environ.get("SUPERMIMIC_NATIVE_DATA_ROOT")
pytestmark = pytest.mark.skipif(not DATA, reason="Set SUPERMIMIC_NATIVE_DATA_ROOT with the prepared ground asset")


def run(log, *args):
    with log.open("w") as stream:
        result = subprocess.run(
            [sys.executable, "-m", "supermimic", "eval-job" if args[0] == "evaluation-job" else "train", *map(str, args[1:] if args[0] == "evaluation-job" else args)],
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            timeout=240,
        )
    assert result.returncode == 0, log.read_text()[-6000:]


@pytest.mark.parametrize("goal_mode", ["reference", "state_relative"])
def test_native_synthetic_prepare_train_resume_and_full_evaluation(tmp_path, goal_mode):
    data = Path(DATA).resolve()
    common = ("--robot", "synthetic", "--data-root", data)
    run(tmp_path / "prepare.log", *common, "--mode", "prepare", "--log-dir", tmp_path / "prepare")
    run(
        tmp_path / "check.log",
        *common,
        "--mode",
        "check",
        "--backend",
        "newton",
        "--no-recovery",
        "--num-envs",
        "4",
        "--log-dir",
        tmp_path / "check",
    )
    checked = json.loads((tmp_path / "check/environment.json").read_text())
    assert checked["managerbased"] and checked["action_dim"] == 4
    assert checked["newton_velocity_policy"]["version"] == 1
    assert checked["native_analytic_observation_max_error"] < 1e-6
    assert checked["action_target_max_error"] < 1e-6
    assert checked["canonical_joint_names"] != checked["simulator_joint_names"]
    run(
        tmp_path / "train.log",
        "--config",
        ROOT / "docs/examples/synthetic-task.json",
        *common,
        "--mode",
        "train",
        "--goal-mode",
        goal_mode,
        "--log-dir",
        tmp_path / "train",
    )
    first = tmp_path / "train/model_2.pt"
    run(
        tmp_path / "resume.log",
        *common,
        "--mode",
        "train",
        "--iterations",
        "3",
        "--resume",
        first,
        "--log-dir",
        tmp_path / "resume",
    )
    saved = torch.load(first, map_location="cpu", weights_only=False)
    resumed = torch.load(tmp_path / "resume/model_3.pt", map_location="cpu", weights_only=False)
    assert saved["config"]["newton_velocity_limits"] is True
    assert saved["robot_contract"]["execution"]["control"]["newton_velocity_limits"]["version"] == 1
    assert resumed["iteration"] == 3 and resumed["optimizer_steps"] > saved["optimizer_steps"]
    assert resumed["rng"]["python"] == saved["rng"]["python"]
    assert resumed["robot_contract"]["execution"]["control"] == saved["robot_contract"]["execution"]["control"]
    for key in ("policy", "wm", "critic"):
        assert all(torch.isfinite(v).all() for v in resumed[key].values())
    config = dict(
        robot="synthetic",
        data_root=str(data),
        motion_file=str(data / "synthetic/motions.yaml"),
        robot_urdf=str(data / "synthetic/synthetic_five.urdf"),
        robot_usd=str(data / "synthetic/usd/synthetic_five/synthetic_five.usda"),
        checkpoint_root=str(tmp_path / "resume"),
        output_root=str(tmp_path / "evaluation"),
    )
    path = tmp_path / "job.local.json"
    path.write_text(json.dumps(config))
    run(
        tmp_path / "evaluation.log",
        "evaluation-job",
        "--config",
        path,
        "--execution",
        "grouped",
        "--scheduling",
        "sequential",
    )
    outputs = list((tmp_path / "evaluation").iterdir())
    assert len(outputs) == 1
    assert json.loads((outputs[0] / "status.json").read_text())["status"] == "complete"
    result = json.loads((outputs[0] / "summary.json").read_text())
    for profile in ("strict", "full_clean"):
        assert result["profiles"][profile]["clips"] == 2
    clean = result["profiles"]["full_clean"]
    assert clean["covered_clips"] == 2 and clean["tracking_success"] is None
    assert [row["steps"] for row in clean["clips_detail"]] == [50, 75]
    assert "/40" not in (outputs[0] / "report.md").read_text()


def test_native_synthetic_recovery(tmp_path):
    run(
        tmp_path / "recovery.log",
        "--robot",
        "synthetic",
        "--mode",
        "check",
        "--backend",
        "newton",
        "--recovery",
        "--num-envs",
        "64",
        "--training-execution",
        "grouped",
        "--data-root",
        Path(DATA),
        "--log-dir",
        tmp_path / "check",
    )
    result = json.loads((tmp_path / "check/environment.json").read_text())
    assert result["finite_rollout_steps"] == 205
    assert result["observed_delay_ticks"] == [0, 1, 2, 3, 4]
    assert result["partial_reset_passed"] and result["protected_boundary_passed"]
