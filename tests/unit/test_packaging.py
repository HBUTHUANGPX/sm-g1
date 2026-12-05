"""Installed CLI and stable serialized identities across the package move."""

import importlib.metadata
import os
import subprocess
import sys
from pathlib import Path

import pytest

from supermimic.contracts.execution import _controller_identity


@pytest.mark.parametrize(
    "suffix,stable,variants",
    [
        (
            "ResetSafeDelayedPDActuator",
            "mimic_baseline.tasks.supermimic.envs.actuators.ResetSafeDelayedPDActuator",
            [
                "mimic_baseline.tasks.supermimic.envs.actuators.",
                "supermimic.envs.actuators.",
                "supermimic.envs.actuators.delayed_pd.",
            ],
        ),
        (
            "SuperMimicDelayedPDActuator",
            "mimic_baseline.tasks.supermimic.envs.actuators.SuperMimicDelayedPDActuator",
            [
                "mimic_baseline.tasks.supermimic.envs.actuators.",
                "supermimic.envs.actuators.",
                "supermimic.envs.actuators.delayed_pd.",
            ],
        ),
        (
            "DelayedTorqueSpeedPDActuator",
            "mimic_baseline.robots.torque_speed_actuator.DelayedTorqueSpeedPDActuator",
            ["mimic_baseline.robots.torque_speed_actuator.", "supermimic.envs.actuators.torque_speed_actuator."],
        ),
    ],
)
def test_moved_controller_preserves_serialized_identity(suffix, stable, variants):
    for prefix in variants:
        assert _controller_identity(prefix + suffix) == stable


def test_grouped_and_historical_aliases_preserve_same_pd_identity():
    stable = "mimic_baseline.tasks.supermimic.envs.actuators.ResetSafeDelayedPDActuator"
    for name in (
        "mimic_baseline.tasks.supermimic.envs.actuators.G1DelayedPDActuator",
        "mimic_baseline.tasks.supermimic.envs.grouped_actuators.GroupedDelayedPD",
        "supermimic.envs.actuators.delayed_pd.G1DelayedPDActuator",
        "supermimic.envs.grouped_actuators.GroupedDelayedPD",
    ):
        assert _controller_identity(name) == stable
    assert _controller_identity("custom.vendor.OtherPD") == "custom.vendor.OtherPD"


def test_installed_console_entry_and_module_help(tmp_path):
    entry = next(iter(importlib.metadata.entry_points(group="console_scripts", name="supermimic")))
    assert callable(entry.load())
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-m", "supermimic", "--help"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "usage:" in result.stdout


def test_legacy_training_script_retains_in_process_diagnostic_hooks():
    script = Path(__file__).resolve().parents[2] / "scripts/train_g1.py"
    code = """
import runpy
import sys
from unittest.mock import patch
from supermimic.cli import train
calls = []
with patch.object(train, 'main', lambda: calls.append(tuple(sys.argv[1:]))):
    with patch('os.execv', side_effect=AssertionError('reexec loses diagnostic hooks')):
        sys.argv = [sys.argv[1], '--mode', 'check']
        runpy.run_path(sys.argv[0], run_name='__main__')
assert calls == [('--mode', 'check')]
"""
    result = subprocess.run([sys.executable, "-P", "-c", code, str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
