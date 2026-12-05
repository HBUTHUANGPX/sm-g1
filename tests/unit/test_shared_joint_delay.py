"""Shared delay primitives must be usable without loading evaluation code."""

import os
import subprocess
import sys
from pathlib import Path


def test_shared_delay_import_does_not_load_evaluation_and_keeps_legacy_identity():
    root = Path(__file__).resolve().parents[2]
    code = """
import sys
from supermimic.envs.joint_delay import JointDelayBuffer, sample_joint_delays
assert 'supermimic.evaluation' not in sys.modules
from supermimic.evaluation.joint_delay import JointDelayBuffer as OldBuffer, sample_joint_delays as old_sample
assert OldBuffer is JointDelayBuffer
assert old_sample is sample_joint_delays
"""
    subprocess.run([sys.executable, "-c", code], check=True, env=dict(os.environ, PYTHONPATH=str(root / "src")))
