"""Native resume regression for the generic CLI goal-mode binding."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch


def test_generic_cli_evaluates_state_relative_checkpoint(tmp_path):
    data = os.environ.get("G1_TEST_DATA_ROOT")
    if not data:
        pytest.skip("Set G1_TEST_DATA_ROOT for native CLI evaluation")
    from dataclasses import asdict

    from supermimic.contracts.layouts import TaskLayout
    from supermimic.learning.config import TrainingConfig
    from supermimic.runtime.configuration import build_models

    cfg = TrainingConfig(
        newton_velocity_limits=False,
        robot_name="g1",
        device="cpu",
        goal_mode="state_relative",
        recovery_enabled=True,
        self_collisions=True,
        actuator_type="delayed_pd",
        num_envs=1,
    )
    layout = TaskLayout(29, tuple(range(29)), 14)
    _, policy, _ = build_models(cfg, layout=layout, small_model=True)
    checkpoint = tmp_path / "model_0.pt"
    torch.save(
        dict(
            format="supermimic-g1-v1",
            iteration=0,
            config=asdict(cfg),
            policy=policy.state_dict(),
            provenance=dict(backend="newton", small_model=True),
        ),
        checkpoint,
    )
    root = Path(__file__).resolve().parents[2]
    output = tmp_path / "evaluation"
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/train_g1.py"),
            "--mode",
            "evaluate",
            "--data-root",
            data,
            "--log-dir",
            str(output),
            "--resume",
            str(checkpoint),
            "--clip-limit",
            "1",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    (tmp_path / "child.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, (result.stdout + result.stderr)[-8000:]
    rows = json.loads((output / "perclip.json").read_text())["clips"]
    assert len(rows) == 1 and rows[0]["steps"] > 0
