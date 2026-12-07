"""Manager terms with simulator-independent analytic helpers."""

import importlib

from supermimic.tasks.tracking.mdp import (
    MDP,
    RELATIVE_ORIENTATION_DIM,
    RewardCfg,
    flatten_state,
    invariant_features,
    normalize_xi,
    relative_root_orientation,
    unflatten_state,
)

__all__ = [
    # Analytic task exports (no isaaclab dependency)
    "RewardCfg",
    "MDP",
    "flatten_state",
    "unflatten_state",
    "invariant_features",
    "normalize_xi",
    "relative_root_orientation",
    "RELATIVE_ORIENTATION_DIM",
    # manager-based terms (importable from submodules after SimulationApp init)
    "ResidualJointPositionAction",
    "joint_pos_residual",
    "joint_vel",
    "body_ang_vel",
    "projected_gravity",
    "motion_goal",
    "last_action",
    "body_position_tracking",
    "body_orientation_tracking",
    "body_linvel_tracking",
    "body_angvel_tracking",
    "root_position_tracking",
    "root_orientation_tracking",
    "action_rate_penalty",
    "joint_limit_penalty",
    "height_termination",
    "tilt_termination",
    "motion_end",
    "time_out",
    "randomize_physics_parameters",
    "randomize_joint_calibration",
    "update_motion_bin_returns",
]


def __getattr__(name: str):
    """Lazy-import manager-based terms to avoid pxr loading before SimulationApp."""
    _actions = {
        "ResidualJointPositionAction": (".actions", "ResidualJointPositionAction"),
    }
    _observations = {
        "joint_pos_residual": (".observations", "joint_pos_residual"),
        "joint_vel": (".observations", "joint_vel"),
        "body_ang_vel": (".observations", "body_ang_vel"),
        "projected_gravity": (".observations", "projected_gravity"),
        "motion_goal": (".observations", "motion_goal"),
        "last_action": (".observations", "last_action"),
    }
    _rewards = {
        "body_position_tracking": (".rewards", "body_position_tracking"),
        "body_orientation_tracking": (".rewards", "body_orientation_tracking"),
        "body_linvel_tracking": (".rewards", "body_linvel_tracking"),
        "body_angvel_tracking": (".rewards", "body_angvel_tracking"),
        "root_position_tracking": (".rewards", "root_position_tracking"),
        "root_orientation_tracking": (".rewards", "root_orientation_tracking"),
        "action_rate_penalty": (".rewards", "action_rate_penalty"),
        "joint_limit_penalty": (".rewards", "joint_limit_penalty"),
    }
    _terminations = {
        "height_termination": (".terminations", "height_termination"),
        "tilt_termination": (".terminations", "tilt_termination"),
        "motion_end": (".terminations", "motion_end"),
        "time_out": (".terminations", "time_out"),
    }
    all_lazy = {**_actions, **_observations, **_rewards, **_terminations}
    if name in all_lazy:
        module_suffix, attr = all_lazy[name]
        module = importlib.import_module(module_suffix, package=__name__)
        return getattr(module, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def randomize_physics_parameters(env, env_ids):
    """Randomize per-environment friction and torso COM once at startup."""
    env.randomization.resample_physics(env_ids)


def randomize_joint_calibration(env, env_ids):
    """Randomize per-episode joint calibration offsets on reset."""
    env.randomization.resample_calibration(env_ids)
    layout = env.mdp.layout
    fixed = tuple(i for i in range(layout.num_joints) if i not in layout.action_indices)
    if not fixed:
        return
    ids = env.randomization._resolve_env_ids(env_ids)
    if ids.numel() == 0:
        return
    calibration = env.xi[ids, layout.calibration].clone()
    calibration[:, fixed] = 0.0
    env.xi[ids, layout.calibration] = calibration


def update_motion_bin_returns(env, env_ids, command_name="motion"):
    # Statistics are updated before reset on every rank, never in this callback.
    cmd = env.command_manager.get_term(command_name)
    return {"mean_bin_mastery": cmd.mean_bin_mastery(), "reset_frame_mean": cmd.mean_reset_frame()}
