"""Structured algorithm and replay settings."""
from dataclasses import dataclass, field
from .networks import ActorCfg, CriticCfg, WorldModelCfg

@dataclass(frozen=True)
class OptimCfg:
    lr: float = 2e-4
    lr_scale: float = 1.0
    lr_decay_iters: int = 250_000
    lr_floor: float = 0.03
    max_grad_norm: float = 1.0

@dataclass(frozen=True)
class ReplayCfg:
    buffer_steps: int = 1000
    warmup_steps: int = 64

@dataclass(frozen=True)
class SuperMimicAlgCfg:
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
    optim: OptimCfg = field(default_factory=OptimCfg)

__all__ = ["OptimCfg", "ReplayCfg", "SuperMimicAlgCfg"]
