"""Construct models in historical world-model, policy, critic RNG order."""
from dataclasses import replace

from ..config.runner import RunnerCfg, validate_learning
from ..modules.critic import Critic
from ..modules.policy import Policy
from ..modules.world_model import WorldModel


def build_policy(cfg: RunnerCfg, *, layout):
    validate_learning(cfg)
    return _build_policy(cfg, layout)


def _build_policy(cfg, layout):
    algorithm = cfg.algorithm
    goal = layout.goal_width(algorithm.goal_mode) * algorithm.goal_frames
    return Policy(layout.obs_dim, goal, hist=algorithm.hist, layout=layout, cfg=cfg.actor).to(cfg.device)


def build_models(cfg, *, layout, small_model=False, actor=None, critic=None, world_model=None):
    if not isinstance(cfg, RunnerCfg):
        cfg = RunnerCfg.from_legacy_config(cfg, small_model=small_model)
        cfg = replace(cfg, actor=actor or cfg.actor, critic=critic or cfg.critic,
                      world_model=world_model or cfg.world_model)
        if actor is not None:
            cfg.algorithm = replace(cfg.algorithm, actor_relative_orientation=actor.use_relative_orientation)
    elif small_model or any(item is not None for item in (actor, critic, world_model)):
        raise ValueError("Set network settings directly on RunnerCfg")
    validate_learning(cfg)
    algorithm = cfg.algorithm
    wm = WorldModel(cfg=cfg.world_model, layout=layout,
                    recovery_enabled=algorithm.recovery_enabled).to(cfg.device)
    policy = _build_policy(cfg, layout)
    goal = layout.goal_width(algorithm.goal_mode) * algorithm.goal_frames
    critic = Critic(layout.critic_dim + goal + int(algorithm.recovery_enabled),
                   cfg=cfg.critic).to(cfg.device)
    return wm, policy, critic


def build_g1_models(cfg, *, small_model=False):
    from ...contracts.layouts import TaskLayout
    return build_models(cfg, layout=TaskLayout(29, tuple(range(29)), 14), small_model=small_model)
