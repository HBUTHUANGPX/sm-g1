"""Episode physics randomization, before the command writes the reset pose."""

from __future__ import annotations


def randomize_physics_parameters(env, env_ids):
    env.randomization.resample(env_ids)
    layout = env.mdp.layout
    fixed = tuple(i for i in range(layout.num_joints) if i not in layout.action_indices)
    if not fixed:
        return
    calibration = env.xi[env_ids, layout.calibration].clone()
    calibration[:, fixed] = 0.0
    env.xi[env_ids, layout.calibration] = calibration
