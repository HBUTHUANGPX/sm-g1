"""Shared delay primitives must be usable without loading evaluation code."""
import os
from pathlib import Path
import subprocess
import sys


def test_shared_delay_import_does_not_load_evaluation_and_keeps_legacy_identity():
    root = Path(__file__).resolve().parents[3]
    code = '''
import sys
from mimic_baseline.tasks.supermimic.envs.joint_delay import JointDelayBuffer, sample_joint_delays
assert 'mimic_baseline.tasks.supermimic.evaluation' not in sys.modules
from mimic_baseline.tasks.supermimic.evaluation.joint_delay import JointDelayBuffer as OldBuffer, sample_joint_delays as old_sample
assert OldBuffer is JointDelayBuffer
assert old_sample is sample_joint_delays
'''
    subprocess.run([sys.executable, '-c', code], check=True,
                   env=dict(os.environ, PYTHONPATH=str(root / 'mimic_baseline/source/mimic_baseline')))
