"""Morphology, source schema and preparation are explicit at the CLI boundary."""
import json
import subprocess
import sys

import numpy as np

from supermimic.contracts.robot import RobotSpec


def test_lafan_source_adapter_uses_declared_morphology(tmp_path):
    from supermimic.data.converters.lafan1 import convert_clip
    spec = RobotSpec('fixture_three', ('c', 'a', 'b'), ('b', 'c'), 'base', ('base',))
    raw = np.zeros((4, 10))
    raw[:, 6] = 1
    raw[:, 7:] = [0.1, 0.2, 0.3]
    source, target = tmp_path / 'clip.csv', tmp_path / 'clip.npz'
    np.savetxt(source, raw, delimiter=',')
    convert_clip(source, target, spec=spec)
    with np.load(target) as motion:
        assert str(motion['robot_name']) == spec.robot_id
        assert tuple(motion['joint_names']) == spec.joint_names
        assert tuple(motion['body_names']) == ('base',)
        np.testing.assert_allclose(motion['joint_pos'], np.tile([0.1, 0.2, 0.3], (6, 1)))


def test_synthetic_training_preflight_never_launches_simulator(tmp_path):
    from supermimic.robots.synthetic.data import write_inputs
    paths, urdf, _ = write_inputs(tmp_path)
    usd = tmp_path / 'fixture.usda'
    usd.write_text('#usda 1.0\n')
    output = tmp_path / 'unused'
    result = subprocess.run([sys.executable, '-m', 'supermimic', 'train', '--robot', 'synthetic', '--data-root', str(tmp_path), '--motion-file', str(tmp_path / 'motions.yaml'), '--robot-urdf', str(urdf), '--robot-usd', str(usd), '--log-dir', str(output), '--dry-run'], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    checked = json.loads(result.stdout)
    assert checked['preflight_passed'] and checked['robot'] == 'synthetic'
    assert checked['validated_clips'] == len(paths)
    assert not output.exists()


def test_synthetic_prepared_defaults_support_read_only_dry_run(tmp_path):
    from types import SimpleNamespace

    from supermimic.robots.synthetic.data import write_inputs
    from supermimic.runtime.preparation import resolve_inputs
    paths, urdf, _ = write_inputs(tmp_path / "synthetic")
    usd = urdf.parent / "usd/synthetic_five/synthetic_five.usda"
    usd.parent.mkdir(parents=True)
    usd.write_text("#usda 1.0\n")
    before = {str(p): p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    args = SimpleNamespace(robot="synthetic", data_root=tmp_path, dry_run=True, motion_file=None, robot_urdf=None, robot_usd=None)
    found, actual_urdf, actual_usd = resolve_inputs(args)
    assert found == paths and (actual_urdf, actual_usd) == (urdf, usd)
    assert before == {str(p): p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
