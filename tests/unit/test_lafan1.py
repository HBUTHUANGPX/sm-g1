import numpy as np
import pytest
import torch

from supermimic.data.converters.lafan1 import convert_clip
from supermimic.robots.registry import get_robot


def test_lafan1_resampling_units_and_last_wrist(tmp_path):
    raw = np.zeros((4, 36), dtype=np.float32)
    raw[:, 0] = np.arange(4) / 30
    raw[:, 6] = 1  # source XYZW
    raw[:, 35] = np.arange(4) / 30 * 2
    source = tmp_path / "walk.csv"
    target = tmp_path / "walk.npz"
    np.savetxt(source, raw, delimiter=",")
    convert_clip(source, target, spec=get_robot("g1").specification())
    with np.load(target, allow_pickle=False) as data:
        assert data["joint_pos"].shape == (6, 29)
        np.testing.assert_allclose(data["joint_pos"][:, -1], np.arange(6) * 0.04, atol=1e-6)
        np.testing.assert_allclose(data["joint_vel"][:, -1], 2.0, atol=1e-5)
        np.testing.assert_allclose(data["body_lin_vel_w"][:, 0, 0], 1.0, atol=1e-5)
        np.testing.assert_allclose(data["body_quat_w"][:, 0], np.tile([1, 0, 0, 0], (6, 1)))
        assert str(data["robot_name"]) == "unitree_g1"
        assert str(data["body_names"][0]) == "pelvis"


def test_original_motion_library_loads_g1_without_neck_padding(tmp_path):
    from test_kinematics import make_urdf

    from supermimic.data.motion import MotionLib
    from supermimic.data.reference import StaticReference
    from supermimic.robots.g1.kinematics import G1Kinematics

    raw = np.zeros((4, 36))
    raw[:, 6] = 1.0
    raw[:, 35] = 0.4
    source = tmp_path / "walk.csv"
    target = tmp_path / "walk.npz"
    np.savetxt(source, raw, delimiter=",")
    convert_clip(source, target, spec=get_robot("g1").specification())
    kin = G1Kinematics(make_urdf(tmp_path), "cpu")
    motion = MotionLib([target], kin, "cpu")
    assert motion.action_dim == 29
    assert torch.allclose(motion.q[:, -1], torch.full_like(motion.q[:, -1], 0.4))
    batch = StaticReference(motion).sample(torch.tensor([0]), torch.tensor([0]), goal_frames=2)
    assert batch.goal().shape == (1, 146)
    assert motion.original_clip_len.tolist() == [6]


def test_changed_source_rebuilds_cache_and_invalid_source_preserves_old_file(tmp_path):
    import pytest

    from supermimic.data.converters.lafan1 import ensure_clip

    source = tmp_path / "walk.csv"
    target = tmp_path / "walk.npz"
    raw = np.zeros((4, 36))
    raw[:, 6] = 1.0
    np.savetxt(source, raw, delimiter=",")
    first = ensure_clip(source, target, spec=get_robot("g1").specification())
    raw[:, 35] = 0.7
    np.savetxt(source, raw, delimiter=",")
    second = ensure_clip(source, target, spec=get_robot("g1").specification())
    assert first != second
    with np.load(target) as data:
        np.testing.assert_allclose(data["joint_pos"][:, -1], 0.7)
    saved = target.read_bytes()
    source.write_text("invalid")
    with pytest.raises(ValueError):
        ensure_clip(source, target, spec=get_robot("g1").specification())
    assert target.read_bytes() == saved


@pytest.mark.parametrize("corruption", ["zip", "missing_array"])
def test_corrupt_cache_is_rebuilt(tmp_path, corruption):
    from supermimic.data.converters.lafan1 import ensure_clip

    source = tmp_path / "walk.csv"
    target = source.with_suffix(".npz")
    raw = np.zeros((4, 36))
    raw[:, 6] = 1
    np.savetxt(source, raw, delimiter=",")
    ensure_clip(source, target, spec=get_robot("g1").specification())
    if corruption == "zip":
        target.write_bytes(target.read_bytes()[:100])
    else:
        with np.load(target) as cache:
            values = dict(cache)
        del values["joint_pos"]
        np.savez_compressed(target, **values)
    ensure_clip(source, target, spec=get_robot("g1").specification())
    with np.load(target) as cache:
        assert cache["joint_pos"].shape == (6, 29)


@pytest.mark.parametrize("corruption", ["quaternion_order", "body_names", "scalar", "one_frame"])
def test_inconsistent_converted_cache_is_rebuilt(tmp_path, corruption):
    from supermimic.data.converters.lafan1 import ensure_clip

    source = tmp_path / "walk.csv"
    target = source.with_suffix(".npz")
    raw = np.zeros((4, 36))
    raw[:, 6] = 1
    np.savetxt(source, raw, delimiter=",")
    ensure_clip(source, target, spec=get_robot("g1").specification())
    with np.load(target) as cache:
        expected = dict(cache)
        values = {k: v.copy() for k, v in expected.items()}
    if corruption == "quaternion_order":
        values["quaternion_order"] = np.asarray("xyzw")
    elif corruption == "body_names":
        values["body_names"] = np.asarray(["wrong_root"])
    elif corruption == "scalar":
        values["joint_pos"] = np.asarray(0.0)
    else:
        for key in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
            values[key] = values[key][:1]
    np.savez_compressed(target, **values)
    ensure_clip(source, target, spec=get_robot("g1").specification())
    with np.load(target) as cache:
        for key, value in expected.items():
            np.testing.assert_array_equal(cache[key], value)
