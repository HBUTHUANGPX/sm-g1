"""Shared delay primitives must be usable without loading evaluation code."""

import os
import subprocess
import sys
from pathlib import Path


def test_shared_delay_import_does_not_load_evaluation():
    root = Path(__file__).resolve().parents[2]
    code = """
import sys
from supermimic.envs.actuators.joint_delay import JointDelayBuffer, sample_joint_delays
assert 'supermimic.evaluation' not in sys.modules
assert JointDelayBuffer.__module__ == 'supermimic.envs.actuators.joint_delay'
"""
    subprocess.run([sys.executable, "-c", code], check=True, env=dict(os.environ, PYTHONPATH=str(root / "src")))
