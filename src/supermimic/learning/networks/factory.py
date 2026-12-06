"""Construct models in fixed world-model, policy, critic initialization order."""

from supermimic.learning.config.runner import RunnerCfg, validate_learning
from supermimic.learning.modules.critic import Critic
from supermimic.learning.modules.policy import Policy
from supermimic.learning.modules.world_model import WorldModel


def build_policy(cfg: RunnerCfg, *, layout):
    validate_learning(cfg)
    return _build_policy(cfg, layout)


def _build_policy(cfg, layout):
    algorithm = cfg.algorithm
    goal = layout.goal_width(algorithm.goal_mode) * algorithm.goal_frames
    return Policy(layout.obs_dim, goal, hist=algorithm.hist, layout=layout, cfg=cfg.actor).to(cfg.device)


def build_models(cfg: RunnerCfg, *, layout):
    validate_learning(cfg)
    algorithm = cfg.algorithm
    wm = WorldModel(cfg=cfg.world_model, layout=layout, recovery_enabled=algorithm.recovery_enabled).to(cfg.device)
    policy = _build_policy(cfg, layout)
    goal = layout.goal_width(algorithm.goal_mode) * algorithm.goal_frames
    critic = Critic(layout.critic_dim + goal + int(algorithm.recovery_enabled), cfg=cfg.critic).to(cfg.device)
    return wm, policy, critic
