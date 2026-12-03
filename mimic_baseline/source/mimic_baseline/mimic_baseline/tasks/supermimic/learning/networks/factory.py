"""Compose original models without changing construction or RNG order."""
def build_g1_models(cfg, *, small_model=False):
    """Construct the original networks, including recovery's privileged clock."""
    from ...contracts.layouts import TaskLayout
    return build_models(cfg, layout=TaskLayout(29, tuple(range(29)), 14), small_model=small_model)


def build_models(cfg, *, layout, small_model=False):
    from ..modules.world_model import WorldModel
    from ..modules.policy import Policy
    from ..modules.critic import Critic
    kwargs = {'hidden': (64, 64)} if small_model else {}
    wm = WorldModel(target_mode=cfg.wm_target_mode, layout=layout,
                    recovery_enabled=cfg.recovery_enabled, **kwargs).to(cfg.device)
    goal = layout.goal_width(getattr(cfg, 'goal_mode', 'reference')) * cfg.goal_frames
    policy = Policy(layout.obs_dim, goal, hist=cfg.hist, layout=layout,
                    actor_relative_orientation=cfg.actor_relative_orientation, **kwargs).to(cfg.device)
    critic = Critic(layout.critic_dim + goal + int(cfg.recovery_enabled)).to(cfg.device)
    return wm, policy, critic
