"""Top-level structured runner settings."""
from dataclasses import dataclass, field
from .algorithm import ReplayCfg, SuperMimicAlgCfg
from .networks import ActorCfg, CriticCfg, WorldModelCfg

@dataclass
class RunnerCfg:
    seed: int = 0
    device: str = "cuda:0"
    iterations: int = 320_000
    save_every: int = 2000
    log_every: int = 50
    eval_every: int = 4000
    log_dir: str = ""
    wm_only_iters: int = 0
    cuda_cache_clear_interval: int = 20
    actor: ActorCfg = field(default_factory=ActorCfg)
    critic: CriticCfg = field(default_factory=CriticCfg)
    world_model: WorldModelCfg = field(default_factory=WorldModelCfg)
    algorithm: SuperMimicAlgCfg = field(default_factory=SuperMimicAlgCfg)
    replay: ReplayCfg = field(default_factory=ReplayCfg)

    @classmethod
    def from_legacy_config(cls, cfg):
        from .algorithm import OptimCfg

        return cls(
            seed=cfg.seed, device=cfg.device, iterations=cfg.iterations,
            save_every=cfg.save_every, log_every=cfg.log_every, eval_every=cfg.eval_every,
            log_dir=cfg.log_dir, wm_only_iters=cfg.wm_only_iters,
            cuda_cache_clear_interval=cfg.cuda_cache_clear_interval,
            actor=ActorCfg(use_relative_orientation=cfg.actor_relative_orientation),
            world_model=WorldModelCfg(target_mode=cfg.wm_target_mode),
            replay=ReplayCfg(buffer_steps=cfg.buffer_steps, warmup_steps=cfg.warmup_steps),
            algorithm=SuperMimicAlgCfg(
                num_envs=cfg.num_envs, utd=cfg.utd, horizon=cfg.horizon, hist=cfg.hist,
                goal_frames=cfg.goal_frames, wm_window=cfg.wm_window, wm_batches=cfg.wm_batches,
                wm_batch_size=cfg.wm_batch, policy_batch_size=cfg.policy_batch,
                gamma=cfg.gamma, gae_lambda=cfg.gae_lambda, action_noise_std=cfg.action_noise,
                critic_epochs=cfg.critic_epochs, critic_minibatches=cfg.critic_minibatches,
                goal_mode=cfg.goal_mode, recovery_enabled=cfg.recovery_enabled,
                actor_relative_orientation=cfg.actor_relative_orientation,
                actor_recompute=cfg.actor_recompute, bound_bootstrap_value=cfg.bound_bootstrap_value,
                optim=OptimCfg(lr=cfg.lr, lr_scale=cfg.lr_scale, lr_decay_iters=cfg.lr_decay_iters,
                               lr_floor=cfg.lr_floor),
            ),
        )


__all__ = ["RunnerCfg"]
