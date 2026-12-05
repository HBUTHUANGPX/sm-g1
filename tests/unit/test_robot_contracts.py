import pytest

from supermimic.contracts.layouts import TaskLayout
from supermimic.contracts.robot import RobotSpec, named_indices


def small_robot():
    return RobotSpec("test", ("a", "b", "c", "d", "e"), ("d", "a"), "root", ("root", "tip"))


def test_nonprefix_binding_and_layout():
    robot = small_robot()
    assert robot.action_indices == (3, 0)
    assert named_indices(("c", "a", "e", "d", "b"), robot.joint_names) == (1, 4, 0, 3, 2)
    layout = TaskLayout(5, (3, 0), 2)
    assert (layout.state_dim, layout.obs_dim, layout.xi_dim, layout.goal_dim) == (25, 18, 9, 19)
    assert layout.joint_pos == slice(15, 20) and layout.joint_vel == slice(20, 25)
    assert layout.critic_dim == 23 + 5 + 6 + 9 + 9
    assert layout.signature() != TaskLayout(5, (0, 3), 2).signature()


@pytest.mark.parametrize("source,selected", [(("a", "a"), ("a",)), (("a",), ("x",)), (("a",), ("a", "a"))])
def test_names_reject_ambiguous_binding(source, selected):
    with pytest.raises(ValueError):
        named_indices(source, selected)


@pytest.mark.parametrize("actions,obs,goal", [(27, 91, 69), (29, 93, 73)])
def test_historical_layouts(actions, obs, goal):
    layout = TaskLayout(29, tuple(range(actions)), 14)
    assert (layout.state_dim, layout.obs_dim, layout.goal_dim, layout.xi_dim) == (73, obs, goal, 33)
    assert layout.invariant_dim == 71 and layout.critic_dim == 184


def test_invalid_specs_and_layouts():
    with pytest.raises(ValueError):
        RobotSpec("test", ("a",), ("a",), "root", ("tip",))
    for args in [(0, (0,), 1), (3, (3,), 1), (3, (0, 0), 1), (3, (), 1)]:
        with pytest.raises(ValueError):
            TaskLayout(*args)


def test_historical_loss_floor():
    assert TaskLayout(29, tuple(range(29)), 14).wm_error_floor == (
        (3e-3,) * 3 + (5e-3,) * 6 + (2e-2,) * 3 + (5e-2,) * 3 + (3e-3,) * 29 + (5e-2,) * 29
    )


def test_task_selections_are_independent_of_robot_actions():
    from supermimic.contracts.layouts import TrackingTaskSpec

    spec = small_robot()
    bound, layout = TrackingTaskSpec(goal_joint_names=("e", "b"), tracked_body_names=("root",)).bind(spec)
    assert spec.tracked_body_names == ("root", "tip") and bound.tracked_body_names == ("root",)
    assert layout.action_indices == (3, 0) and layout.goal_indices == (4, 1) and layout.num_bodies == 1
    with pytest.raises(ValueError):
        TrackingTaskSpec(goal_joint_names=("missing",)).bind(spec)


def test_contracts_freeze_inputs_and_reject_nonfinite_fixed_pose():
    joints = ["a", "b"]
    actions = ["b"]
    spec = RobotSpec("tiny", joints, actions, "root", ["root"], fixed_joint_positions=[("a", 0.2)])
    joints.append("c")
    actions[0] = "a"
    assert spec.joint_names == ("a", "b") and spec.action_indices == (1,)
    indices = [1]
    layout = TaskLayout(2, indices, 1)
    indices[0] = 0
    assert layout.action_indices == (1,)
    with pytest.raises(ValueError):
        RobotSpec("tiny", ("a", "b"), ("b",), "root", ("root",), fixed_joint_positions=(("a", float("nan")),))


def test_flat_tracking_can_select_bodies_without_recovery_roles():
    from supermimic.contracts.layouts import TrackingTaskSpec
    from supermimic.robots.g1.specification import robot_spec

    robot = robot_spec()
    selected, layout = TrackingTaskSpec(tracked_body_names=("pelvis",)).bind(robot)
    assert layout.num_bodies == 1 and selected.recovery_anchor == "torso_link"
    with pytest.raises(ValueError):
        selected.recovery_indices()
    assert robot.recovery_indices()[0] == 7
