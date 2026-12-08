"""Structured algorithm and replay settings."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OptimCfg:
    lr: float = 2e-4
    lr_scale: float = 1.0
    lr_decay_iters: int = 250_000
    lr_floor: float = 0.03
    actor_betas: tuple[float, float] = (0.9, 0.95)
    critic_betas: tuple[float, float] = (0.9, 0.999)
    world_model_betas: tuple[float, float] = (0.9, 0.999)
    actor_grad_value_clip: float = 0.1
    max_grad_norm: float = 1.0
    grad_check: str = "strict"
    actor_opt: str = "adam"
    world_model_opt: str = "adam"
    pi_lr_mult: float = 1.0
    lr_decay_ret: float = 0.0
    lr_decay_len: int = 300
    lr_decay_by: int = 0
    cot_clip: float = 0.0


@dataclass(frozen=True)
class ReplayCfg:
    buffer_steps: int = 1000
    warmup_steps: int = 64


@dataclass(frozen=True)
class SuperMimicAlgCfg:
    goal_mode: str = "reference"
    recovery_enabled: bool = False
    actor_recompute: str = "none"
    bound_bootstrap_value: bool = True
    num_envs: int = 4096
    utd: float = 0.4
    horizon: int = 32
    hist: int = 10
    goal_frames: int = 10
    wm_window: int = 8
    wm_batches: int = 10
    wm_batch_size: int = 2048
    policy_batch_size: int = 4096
    gamma: float = 0.99
    gae_lambda: float = 0.95
    action_noise_std: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    policy_ema: float = 0.0
    wm_mirror: float = 0.0
    cuda_graph: bool = False
    optim: OptimCfg = field(default_factory=OptimCfg)


__all__ = ["OptimCfg", "ReplayCfg", "SuperMimicAlgCfg"]
