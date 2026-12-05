"""CPU integration checks against the installed IsaacLab actuator API."""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("isaaclab")
from isaaclab.utils.types import ArticulationActions  # noqa: E402 -- optional runtime checked above

from supermimic.envs.actuators.torque_speed_actuator import (  # noqa: E402 -- optional runtime checked above
    DelayedTorqueSpeedPDActuator,
    DelayedTorqueSpeedPDActuatorCfg,
)


@pytest.mark.parametrize("hard_limit", [True, False], ids=["hard", "soft"])
def test_native_compute_preserves_speed_clipping(hard_limit):
    """Catch a clipping signature mismatch and stale pre-integration velocity."""
    cfg = DelayedTorqueSpeedPDActuatorCfg(
        joint_names_expr=["joint"],
        stiffness=10.0,
        damping=2.0,
        actuator_effort_limit=8.0,
        min_delay=0,
        max_delay=0,
        speed_step_rpm=60.0,
        torque_limits_nm=(10.0, 6.0, 2.0),
        hard_tn_limit=hard_limit,
    )
    actuator = DelayedTorqueSpeedPDActuator(cfg, joint_names=["joint"], joint_ids=slice(None), num_envs=2, device="cpu")
    # Non-boundary speeds exercise upper-bin selection, both velocity signs,
    # the beyond-table sentinel, and a later return to zero speed.
    for speed, limit, soft_cost in [
        (0.0, 10.0, 0.0),
        (math.pi, 6.0, 0.04),
        (-3.0 * math.pi, 2.0, 0.36),
        (5.0 * math.pi, 0.0, 0.64),
        (0.0, 10.0, 0.0),
    ]:
        velocity = torch.full((2, 1), speed)
        action = ArticulationActions(
            joint_positions=torch.tensor([[1.0], [-1.0]]),
            joint_velocities=velocity.clone(),
            joint_efforts=torch.tensor([[2.0], [-2.0]]),
        )
        result = actuator.compute(action, torch.zeros_like(velocity), velocity)
        torch.testing.assert_close(actuator.computed_effort, torch.tensor([[12.0], [-12.0]]))
        bound = limit if hard_limit else 8.0
        torch.testing.assert_close(result.joint_efforts, torch.tensor([[bound], [-bound]]))
        assert result.joint_positions is None and result.joint_velocities is None
        if not hard_limit:
            torch.testing.assert_close(actuator.tn_excess, torch.full((2, 1), soft_cost))


def test_native_delay_and_partial_reset_use_replacement_buffers():
    """Native reset must update the histories actually consumed by compute."""
    cfg = DelayedTorqueSpeedPDActuatorCfg(
        joint_names_expr=["joint"],
        stiffness=1.0,
        damping=1.0,
        actuator_effort_limit=1000.0,
        min_delay=2,
        max_delay=2,
        speed_step_rpm=60.0,
        torque_limits_nm=(1000.0, 1000.0),
    )
    actuator = DelayedTorqueSpeedPDActuator(cfg, joint_names=["joint"], joint_ids=slice(None), num_envs=2, device="cpu")
    actuator.reset(None)
    buffers = (
        actuator.positions_delay_buffer,
        actuator.velocities_delay_buffer,
        actuator.efforts_delay_buffer,
    )
    for buffer in buffers:
        torch.testing.assert_close(buffer.time_lags, torch.tensor([2, 2]))

    def compute(targets):
        # All three command histories contribute to output.
        values = torch.tensor(targets, dtype=torch.float32).reshape(2, 1)
        zeros = torch.zeros_like(values)
        result = actuator.compute(
            ArticulationActions(
                joint_positions=values,
                joint_velocities=values,
                joint_efforts=values,
            ),
            zeros,
            zeros,
        )
        return result.joint_efforts.flatten()

    torch.testing.assert_close(compute([1, 10]), torch.tensor([3.0, 30.0]))
    torch.testing.assert_close(compute([2, 20]), torch.tensor([3.0, 30.0]))
    torch.testing.assert_close(compute([3, 30]), torch.tensor([3.0, 30.0]))
    torch.testing.assert_close(compute([4, 40]), torch.tensor([6.0, 60.0]))
    actuator.reset(torch.tensor([0]))
    for buffer in buffers:
        torch.testing.assert_close(buffer.time_lags, torch.tensor([2, 2]))
    # Reset row uses only new history; the other row retains its two-step lag.
    torch.testing.assert_close(compute([5, 50]), torch.tensor([15.0, 90.0]))
    torch.testing.assert_close(compute([6, 60]), torch.tensor([15.0, 120.0]))
    torch.testing.assert_close(compute([7, 70]), torch.tensor([15.0, 150.0]))
    torch.testing.assert_close(compute([8, 80]), torch.tensor([18.0, 180.0]))
