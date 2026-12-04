"""Compose original models without changing construction or RNG order."""
def build_g1_models(cfg, *, small_model=False):
    """Construct the original networks, including recovery's privileged clock."""
    from ...contracts.layouts import TaskLayout
    return build_models(cfg, layout=TaskLayout(29, tuple(range(29)), 14), small_model=small_model)


def build_models(cfg, *, layout, small_model=False, actor=None, critic=None, world_model=None):
    from dataclasses import replace

    from ..config.networks import ActorCfg, CriticCfg, WorldModelCfg
    from ..modules.world_model import WorldModel
    from ..modules.policy import Policy
    from ..modules.critic import Critic

    if actor is None:
        actor = ActorCfg(use_relative_orientation=cfg.actor_relative_orientation)
        if small_model:
            actor = replace(actor, hidden_dims=(64, 64))
    if world_model is None:
        world_model = WorldModelCfg(target_mode=cfg.wm_target_mode)
        if small_model:
            world_model = replace(world_model, hidden_dims=(64, 64))
    wm = WorldModel(cfg=world_model, layout=layout,
                    recovery_enabled=cfg.recovery_enabled).to(cfg.device)
    goal = layout.goal_width(getattr(cfg, "goal_mode", "reference")) * cfg.goal_frames
    policy = Policy(layout.obs_dim, goal, hist=cfg.hist, layout=layout, cfg=actor).to(cfg.device)
    value = Critic(layout.critic_dim + goal + int(cfg.recovery_enabled),
                   cfg=critic or CriticCfg()).to(cfg.device)
    return wm, policy, value
