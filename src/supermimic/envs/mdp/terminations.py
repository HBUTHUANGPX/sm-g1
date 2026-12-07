"""The real-step counterparts of MDP.termination, plus true truncations."""

from __future__ import annotations

from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG


def height_termination(env, command_name="motion", threshold=DEFAULT_MDP_CFG.reward.term_height):
    ref_batch = env.next_ref_batch() if command_name == "motion" and hasattr(env, "next_ref_batch") else env.command_manager.get_term(command_name).next_reference_batch()
    return (ref_batch.now.p[:, 2] - env.post_state()[0][:, 2]).abs() > threshold


def tilt_termination(env, command_name="motion", threshold=DEFAULT_MDP_CFG.reward.term_tilt):
    ref_batch = env.next_ref_batch() if command_name == "motion" and hasattr(env, "next_ref_batch") else env.command_manager.get_term(command_name).next_reference_batch()
    return (ref_batch.now.R[:, 2, 2] - env.post_state()[1][:, 2, 2]).abs() > threshold


def ankle_termination(env, threshold=DEFAULT_MDP_CFG.recovery.endpoint_threshold):
    return env.tracking_errors()[:, 2] > threshold


def wrist_termination(env, threshold=DEFAULT_MDP_CFG.recovery.endpoint_threshold):
    return env.tracking_errors()[:, 3] > threshold


def motion_end(env, command_name="motion"):
    return env.command_manager.get_term(command_name).at_clip_end()


def time_out(env):
    return env.episode_length_buf >= env.max_episode_length
