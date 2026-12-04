"""Manager reward terms sharing the analytic SuperMimic MDP's FK/errors."""

from __future__ import annotations

from mimic_baseline.tasks.supermimic.core.configuration import DEFAULT_MDP_CFG

import torch


def bind_reward_terms(rewards, cfg):
    """Set Isaac Lab term parameters before RewardManager copies its config."""
    for name, field in (
        ("body_position", "body_pos"),
        ("body_orientation", "body_ori"),
        ("body_linvel", "body_linvel"),
        ("body_angvel", "body_angvel"),
        ("root_position", "root_pos"),
        ("root_orientation", "root_ori"),
    ):
        term = getattr(rewards, name)
        term.params["std"] = getattr(cfg, f"{field}_std")
        term.weight = getattr(cfg, f"w_{field}")
    rewards.action_rate.weight = cfg.w_action_rate
    rewards.joint_limit.weight = cfg.w_joint_limit


def body_position_tracking(env, command_name="motion", std=DEFAULT_MDP_CFG.reward.body_pos_std):
    return torch.exp(-env.reward_terms()["e_body_pos"] / std**2)


def body_orientation_tracking(env, command_name="motion", std=DEFAULT_MDP_CFG.reward.body_ori_std):
    return torch.exp(-env.reward_terms()["e_body_ori"] / std**2)


def body_linvel_tracking(env, command_name="motion", std=DEFAULT_MDP_CFG.reward.body_linvel_std):
    return torch.exp(-env.reward_terms()["e_body_linvel"] / std**2)


def body_angvel_tracking(env, command_name="motion", std=DEFAULT_MDP_CFG.reward.body_angvel_std):
    return torch.exp(-env.reward_terms()["e_body_angvel"] / std**2)


def root_position_tracking(env, command_name="motion", std=DEFAULT_MDP_CFG.reward.root_pos_std):
    return torch.exp(-env.reward_terms()["e_root_pos"] / std**2)


def root_orientation_tracking(env, command_name="motion", std=DEFAULT_MDP_CFG.reward.root_ori_std):
    return torch.exp(-env.reward_terms()["e_root_ori"] / std**2)


def action_rate_penalty(env):
    return env.reward_terms()["action_rate"]


def joint_limit_penalty(env):
    return env.reward_terms()["joint_limit"]
