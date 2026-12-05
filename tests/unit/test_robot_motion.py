from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.contracts.robot import RobotSpec
from supermimic.data.motion import MotionLib
from supermimic.data.reference import StaticReference


def fixture(tmp_path, names=("c", "a", "e", "d", "b"), robot_id="test"):
    spec = RobotSpec("test", tuple("abcde"), ("d", "a"), "root", ("root", "tip"))
    kin = SimpleNamespace(
        spec=spec,
        joint_names=spec.joint_names,
        action_indices=spec.action_indices,
        action_dim=2,
        tracked_body_names=spec.tracked_body_names,
        root_body_name="root",
        off_p=torch.zeros(1, 3),
        off_R=torch.eye(3)[None],
        axes=torch.ones(1, 3),
        q_lo=-torch.ones(5),
        q_hi=torch.ones(5),
    )
    kin.forward = lambda p, R, v, w, q, qd: (
        p[:, None].expand(-1, 2, 3),
        R[:, None].expand(-1, 2, 3, 3),
        v[:, None].expand(-1, 2, 3),
        w[:, None].expand(-1, 2, 3),
    )
    path = tmp_path / "motion.npz"
    np.savez(
        path,
        fps=50.0,
        robot_name=robot_id,
        joint_names=names,
        body_names=["root"],
        joint_pos=np.tile([ord(n) - 97 for n in names], (3, 1)),
        joint_vel=np.ones((3, len(names))),
        body_pos_w=np.zeros((3, 1, 3)),
        body_quat_w=np.tile([1.0, 0, 0, 0], (3, 1, 1)),
        body_lin_vel_w=np.zeros((3, 1, 3)),
        body_ang_vel_w=np.zeros((3, 1, 3)),
    )
    return path, kin


def test_motion_nonprefix_and_permuted_source(tmp_path):
    path, kin = fixture(tmp_path)
    motion = MotionLib([path], kin, "cpu")
    assert motion.q.shape[-1] == 5
    assert motion.q[0].tolist() == [0, 1, 2, 3, 4]
    assert motion.qd[3:].count_nonzero() == 0
    assert motion.original_clip_len.tolist() == [3]
    batch = StaticReference(motion).sample(torch.tensor([0]), torch.tensor([0]), goal_frames=1)
    assert batch.goal()[0, 15:17].tolist() == [3, 0]
    assert torch.equal(batch.goal(), motion.goal(torch.tensor([0]), 1))


@pytest.mark.parametrize(
    "names,robot_id", [(("a", "b", "c", "d", "d"), "test"), (("a", "b", "c", "d"), "test"), (tuple("abcde"), "other")]
)
def test_bad_motion_identity_fails(tmp_path, names, robot_id):
    path, kin = fixture(tmp_path, names, robot_id)
    with pytest.raises(ValueError):
        MotionLib([path], kin, "cpu")


def test_missing_fixed_servo_is_explicit(tmp_path):
    from dataclasses import replace

    path, kin = fixture(tmp_path, names=("a", "b", "c", "d"))
    kin.spec = replace(kin.spec, fixed_joint_positions=(("e", 0.7),))
    motion = MotionLib([path], kin, "cpu")
    assert torch.allclose(motion.q[:, -1], torch.full_like(motion.q[:, -1], 0.7))
    assert motion.qd[:, -1].count_nonzero() == 0


def test_motion_rejects_nonfinite_values(tmp_path):
    path, kin = fixture(tmp_path)
    with np.load(path) as data:
        payload = dict(data)
    payload["joint_pos"] = payload["joint_pos"].astype(float)
    payload["joint_pos"][0, 0] = np.nan
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="finite"):
        MotionLib([path], kin, "cpu")


@pytest.mark.parametrize("clean", [False, True])
def test_small_robot_full_evaluation_uses_its_layout(tmp_path, clean):
    from test_evaluation_profiles import FollowingEnv

    from supermimic.evaluation.rollout import evaluate_tracking

    path, kin = fixture(tmp_path)
    motion = MotionLib([path, path], kin, "cpu")
    env = FollowingEnv(motion)
    env.a_prev = torch.zeros(2, 2)
    env.xi = torch.zeros(2, 9)
    env.policy_observation = lambda: torch.zeros(2, 18)
    rows = evaluate_tracking(
        env,
        motion,
        SimpleNamespace(layout=motion.layout, max_step_reward=0.25),
        lambda h, g: torch.zeros(2, 2),
        goal_frames=1,
        hist=2,
        use_original_lengths=True,
        no_termination=clean,
    )
    assert [row["steps"] for row in rows] == [2, 2]
    assert all(row["joint_rmse"] == 0 for row in rows)
    for row in rows:
        assert row["normalized_return"] == pytest.approx(row["return"] / (0.25 * row["steps"]))


def test_parser_catalog_matches_loaded_order_and_provenance(tmp_path):
    from supermimic.data.motion import MotionParser

    path, kin = fixture(tmp_path)
    catalog = tmp_path / "motions.yaml"
    groups = {"motion_group": {"second": [path.name], "first": [path.name]}}
    selected = MotionParser.select_paths(groups, catalog)
    assert selected == [str(path), str(path)]
    catalog.write_text("motion_group:\n  second: [motion.npz]\n  first: [motion.npz]\n")
    motion = MotionLib.from_yaml(catalog, kin, "cpu")
    assert list(motion.paths) == selected
    assert motion.original_clip_len.tolist() == [3, 3]
