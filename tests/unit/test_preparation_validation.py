"""Preparation must validate real normalized inputs before reporting success."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_robot_kinematics import fixture

from supermimic.runtime import preparation as configuration


def inputs(tmp_path, monkeypatch):
    from supermimic.core.kinematics import URDFKinematics

    urdf, spec = fixture(tmp_path)
    usd = tmp_path / "tiny.usda"
    usd.write_text('#usda 1.0\ndef Xform "Robot" {}\n')
    # Real FK and MotionLib; replace only preset lookup for this private fixture.
    monkeypatch.setattr(
        "supermimic.runtime.preparation.get_robot",
        lambda name: SimpleNamespace(kinematics=lambda path, device, cfg=None: URDFKinematics(path, device, spec=spec)),
    )
    path = tmp_path / "motion.npz"
    np.savez(
        path,
        fps=50.0,
        robot_name="tiny",
        joint_names=spec.joint_names,
        body_names=["root"],
        joint_pos=np.zeros((3, 5)),
        joint_vel=np.zeros((3, 5)),
        body_pos_w=np.zeros((3, 1, 3)),
        body_quat_w=np.tile([1.0, 0, 0, 0], (3, 1, 1)),
        body_lin_vel_w=np.zeros((3, 1, 3)),
        body_ang_vel_w=np.zeros((3, 1, 3)),
    )
    args = SimpleNamespace(robot="tiny", motion_file=path)
    return args, path, urdf, usd


def test_prepared_normalized_data_is_validated_not_converted(tmp_path, monkeypatch):
    args, path, urdf, usd = inputs(tmp_path, monkeypatch)
    result = configuration.validate_prepared_inputs(args, [path], urdf, usd)
    assert result == {"operation": "validated", "validated_clips": 1, "converted_clips": 0}


@pytest.mark.parametrize("damage", ["missing", "empty", "bad", "identity", "yaml_empty", "yaml_missing", "urdf", "usd"])
def test_prepare_rejects_invalid_input(tmp_path, monkeypatch, damage):
    args, path, urdf, usd = inputs(tmp_path, monkeypatch)
    if damage == "missing":
        path.unlink()
    elif damage == "empty":
        path.write_bytes(b"")
    elif damage == "bad":
        path.write_text("not a motion")
    elif damage == "identity":
        with np.load(path) as data:
            values = dict(data)
        values["robot_name"] = "other"
        np.savez(path, **values)
    elif damage.startswith("yaml"):
        path = tmp_path / "motions.yaml"
        args.motion_file = path
        path.write_text("{}" if damage == "yaml_empty" else "motion_group: {test: [missing.npz]}")
    elif damage == "urdf":
        urdf.write_text("not URDF")
    elif damage == "usd":
        usd.write_bytes(b"")
    with pytest.raises((ValueError, OSError, EOFError)):
        configuration.validate_prepared_inputs(args, [path], urdf, usd)


@pytest.mark.parametrize("fps", [[], [50.0, 60.0], [50.0, float("nan")]])
def test_prepare_rejects_non_scalar_sampling_rate(tmp_path, monkeypatch, fps):
    args, path, urdf, usd = inputs(tmp_path, monkeypatch)
    with np.load(path) as data:
        values = dict(data)
    values["fps"] = np.asarray(fps)
    np.savez(path, **values)
    with pytest.raises(ValueError, match="fps.*scalar"):
        configuration.validate_prepared_inputs(args, [path], urdf, usd)


@pytest.mark.parametrize("fps", [50.0, [50.0]])
def test_prepare_retains_scalar_sampling_rate_encodings(tmp_path, monkeypatch, fps):
    args, path, urdf, usd = inputs(tmp_path, monkeypatch)
    with np.load(path) as data:
        values = dict(data)
    values["fps"] = np.asarray(fps)
    np.savez(path, **values)
    assert configuration.validate_prepared_inputs(args, [path], urdf, usd)["validated_clips"] == 1
