"""Manager terms in the same canonical order and units as MDP.obs."""

from __future__ import annotations

from supermimic.tasks.tracking.mdp import relative_root_orientation


def bind_observation_noise(observations, noise):
    """Configure the same sensor amplitudes used in imagined observations."""
    group = observations.supermimic_obs
    for term, width in (
        (group.joint_pos_residual, noise.joint_pos),
        (group.joint_vel, noise.joint_vel),
        (group.body_ang_vel, noise.angular_velocity),
        (group.projected_gravity, noise.projected_gravity),
    ):
        if term.noise is not None:
            term.noise.n_min, term.noise.n_max = -width, width
    relative = observations.supermimic_relative_orientation
    if relative is not None and relative.ref_root_rot6d_in_root.noise is not None:
        relative.ref_root_rot6d_in_root.noise.n_min = -noise.relative_orientation
        relative.ref_root_rot6d_in_root.noise.n_max = noise.relative_orientation


def _state(env):
    return env.obs_state() if hasattr(env, "obs_state") else env.state()


def joint_pos_residual(env):
    cmd = env.command_manager.get_term("motion")
    if hasattr(env, "obs_state"):
        return env.obs_state()[4] - cmd.default_q - env.xi[:, cmd.layout.calibration]
    return env.scene["robot"].data.joint_pos.torch[:, cmd.joint_ids] - cmd.default_q - env.xi[:, cmd.layout.calibration]


def joint_vel(env):
    if hasattr(env, "obs_state"):
        return env.obs_state()[5]
    cmd = env.command_manager.get_term("motion")
    return env.scene["robot"].data.joint_vel.torch[:, cmd.joint_ids]


def body_ang_vel(env):
    _, rotation, _, angular_velocity, _, _ = _state(env)
    return (rotation.transpose(-1, -2) @ angular_velocity.unsqueeze(-1)).squeeze(-1)


def projected_gravity(env):
    return -_state(env)[1][:, 2, :]


def ref_root_rot6d_in_root(env):

    cmd = env.command_manager.get_term("motion")
    return relative_root_orientation(_state(env)[1], cmd.reference_batch().now.R)


def motion_goal(env, command_name="motion"):
    cmd = env.command_manager.get_term(command_name)
    if env.cfg.goal_mode == "state_relative":
        return cmd.reference_batch(goal_frames=cmd.cfg.goal_frames).goal(
            mode="state_relative",
            rotation=env.state()[1],
        )
    return cmd.compute_goal(env)


def last_action(env):
    # ActionManager clears selected rows at reset and retains the action that
    # was just applied for the next observation.
    return env.action_manager.action
