from types import SimpleNamespace

import pytest

from supermimic.contracts.execution import robot_contract, validate_robot_contract
from supermimic.contracts.layouts import TaskLayout
from supermimic.robots.registry import get_robot
from tests.helpers.checkpoint_fixtures import build_fixture_models as build_models


def test_checkpoint_rejects_same_width_different_order():
    from dataclasses import replace

    spec = get_robot("g1").specification()
    layout = TaskLayout(29, tuple(range(29)), 14)
    ck = {"robot_contract": robot_contract(spec, layout)}
    validate_robot_contract(ck, spec, layout)
    other = replace(spec, action_joint_names=tuple(reversed(spec.action_joint_names)))
    with pytest.raises(ValueError, match="contract"):
        validate_robot_contract(ck, other, layout)
    with pytest.raises(ValueError, match="contract"):
        validate_robot_contract(ck, spec, TaskLayout(29, tuple(reversed(range(29))), 14))


def test_legacy_g1_checkpoint_has_explicit_schema_boundary():
    spec = get_robot("g1").specification()
    layout = TaskLayout(29, tuple(range(29)), 14)
    from supermimic.learning.utils.checkpoint import Checkpointer

    ck = Checkpointer.load({"format": "supermimic-g1-v1", "config": {"robot_name": "g1"}})
    validate_robot_contract(ck, spec, layout)
    with pytest.raises(ValueError):
        validate_robot_contract(ck, spec, TaskLayout(29, tuple(reversed(range(29))), 14))
    with pytest.raises(ValueError):
        validate_robot_contract({"format": "unknown"}, spec, layout)


def test_generic_model_factory_uses_goal_selection():
    cfg = SimpleNamespace(
        wm_target_mode="residual",
        recovery_enabled=True,
        device="cpu",
        hist=2,
        goal_frames=3,
        goal_mode="reference",
        actor_relative_orientation=True,
    )
    layout = TaskLayout(5, (3, 0), 2, goal_indices=(4, 1, 0))
    wm, policy, critic = build_models(cfg, layout=layout, small_model=True)
    assert wm.out_dim == 25 and policy.goal_dim == 21 * 3 and policy.obs_dim == 18


def test_generic_registry_task_layout_controls_goal_and_tracking(tmp_path):
    from test_kinematics import make_urdf

    cfg = SimpleNamespace(goal_joint_names=("right_wrist_yaw_joint", "left_hip_pitch_joint"), tracked_body_names=None)
    kin = get_robot("g1").kinematics(make_urdf(tmp_path), "cpu", cfg=cfg)
    assert kin.layout.goal_indices == (28, 0) and kin.layout.goal_dim == 19
    from supermimic.contracts.layouts import TaskLayout

    assert TaskLayout.from_kinematics(kin) == kin.layout
