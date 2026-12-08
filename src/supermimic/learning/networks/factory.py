"""Construct models in fixed world-model, policy, critic initialization order."""

from supermimic.learning.config.runner import RunnerCfg, validate_learning
from supermimic.learning.modules.critic import Critic
from supermimic.learning.modules.policy import Policy
from supermimic.learning.modules.world_model import WorldModel


def build_policy(cfg: RunnerCfg, *, layout, ref_q0=None, ref_alpha=None):
    validate_learning(cfg)
    return _build_policy(cfg, layout, ref_q0=ref_q0, ref_alpha=ref_alpha)


def _build_policy(cfg, layout, *, ref_q0=None, ref_alpha=None):
    algorithm = cfg.algorithm
    goal = layout.goal_width(algorithm.goal_mode) * algorithm.goal_frames
    ref_goal_offset = 15 if algorithm.goal_mode == "reference" else 0
    return Policy(
        layout.obs_dim,
        goal,
        hist=algorithm.hist,
        layout=layout,
        cfg=cfg.actor,
        ref_q0=ref_q0,
        ref_alpha=ref_alpha,
        ref_goal_offset=ref_goal_offset,
    ).to(cfg.device)


def build_models(cfg: RunnerCfg, *, layout, ref_q0=None, ref_alpha=None):
    validate_learning(cfg)
    algorithm = cfg.algorithm
    wm = WorldModel(cfg=cfg.world_model, layout=layout, recovery_enabled=algorithm.recovery_enabled).to(cfg.device)
    policy = _build_policy(cfg, layout, ref_q0=ref_q0, ref_alpha=ref_alpha)
    goal = layout.goal_width(algorithm.goal_mode) * algorithm.goal_frames
    critic = Critic(layout.critic_dim + goal + int(algorithm.recovery_enabled), cfg=cfg.critic).to(cfg.device)
    return wm, policy, critic
