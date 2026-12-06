import pytest
import torch
from isaaclab.actuators import DelayedPDActuator as IsaacDelayedPDActuator
from isaaclab.utils.types import ArticulationActions

from supermimic.envs.actuators.delayed_pd import DelayedPDActuator, DelayedPDActuatorCfg


@pytest.mark.parametrize("lag", [0, 2, 4])
def test_delayed_pd_matches_native_and_reset_writes_do_not_advance(lag):
    cfg = DelayedPDActuatorCfg(
        joint_names_expr=["joint"],
        stiffness=30.0,
        damping=2.0,
        effort_limit=50.0,
        effort_limit_sim=50.0,
        min_delay=lag,
        max_delay=lag,
    )
    native = IsaacDelayedPDActuator(cfg.copy(), ["joint"], slice(None), 4, "cuda:0")
    new = DelayedPDActuator(cfg.copy(), ["joint"], slice(None), 4, "cuda:0")

    def compute(a, target):
        zeros = torch.zeros_like(target)
        return a.compute(
            ArticulationActions(
                joint_positions=target.clone(), joint_velocities=zeros.clone(), joint_efforts=zeros.clone()
            ),
            zeros,
            zeros,
        ).joint_efforts

    for step in range(15):
        if step in (0, 8):
            ids = None if step == 0 else torch.tensor([0, 2], device="cuda:0")
            native.reset(ids)
            new.reset(ids)
            head = new.positions_delay_buffer._head
            lengths = new.positions_delay_buffer._lengths.clone()
            new.reset_sync_only = True
            compute(new, torch.full((4, 1), 9.0, device="cuda:0"))
            new.reset_sync_only = False
            assert new.positions_delay_buffer._head == head
            torch.testing.assert_close(new.positions_delay_buffer._lengths, lengths)
        target = torch.full((4, 1), step * 0.05, device="cuda:0")
        torch.testing.assert_close(compute(new, target), compute(native, target), rtol=0, atol=0)
    for _ in range(lag + 1):
        saturated = compute(new, torch.full((4, 1), 100.0, device="cuda:0"))
    assert (saturated == 50).all()
    assert not hasattr(new, "_torque_speed_limiter")


def test_g1_factory_selects_delayed_pd_without_tn(tmp_path):
    from supermimic.robots.g1.asset import make_g1_robot_cfg
    from supermimic.robots.g1.specification import G1_JOINT_NAMES

    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        "<robot>"
        + "".join(f'<joint name="{n}"><limit effort="50" velocity="10"/></joint>' for n in G1_JOINT_NAMES)
        + "</robot>"
    )
    cfg, scales = make_g1_robot_cfg("robot.usda", urdf, actuator_type="delayed_pd", min_delay=0, max_delay=4)
    assert len(scales) == len(cfg.actuators) == 29
    for actuator in cfg.actuators.values():
        assert actuator.class_type is DelayedPDActuator
        assert actuator.min_delay == 0 and actuator.max_delay == 4
        assert actuator.effort_limit == 50
    with pytest.raises(ValueError, match="delay"):
        make_g1_robot_cfg("robot.usda", urdf, max_delay=4)


def test_native_controller_alias_matches_grouped_contract(tmp_path):
    from types import SimpleNamespace

    from supermimic.envs.actuators.grouped_actuators import group_delayed_pd_actuators
    from supermimic.envs.inspection.control_contract import control_signature
    from supermimic.robots.g1.asset import make_g1_robot_cfg
    from supermimic.robots.registry import get_robot

    spec = get_robot("g1").specification()
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(
        "<robot>"
        + "".join(f'<joint name="{n}"><limit effort="50" velocity="10"/></joint>' for n in spec.joint_names)
        + "</robot>"
    )
    robot, _ = make_g1_robot_cfg("robot.usda", urdf, actuator_type="delayed_pd", min_delay=0, max_delay=4)
    cfg = SimpleNamespace(actuator_type="delayed_pd", scene=SimpleNamespace(robot=robot))
    env = SimpleNamespace(
        cfg=cfg,
        mdp=SimpleNamespace(kin=SimpleNamespace(spec=spec)),
        default_q=torch.zeros(29),
        action_scale=torch.ones(29),
    )
    original = control_signature(env)
    group_delayed_pd_actuators(cfg)
    assert control_signature(env) == original
