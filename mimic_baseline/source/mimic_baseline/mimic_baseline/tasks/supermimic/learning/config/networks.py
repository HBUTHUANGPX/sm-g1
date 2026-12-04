"""Structured network settings layered over the legacy training ABI."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ActorCfg:
    z_dim: int = 32
    hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
    activation: str = "elu"
    layer_norm: bool = False
    output_weight_scale: float = 0.01
    use_relative_orientation: bool = True

@dataclass(frozen=True)
class CriticCfg:
    hidden_dims: tuple[int, ...] = (256, 128)
    activation: str = "elu"
    layer_norm: bool = False

@dataclass(frozen=True)
class WorldModelCfg:
    hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
    activation: str = "silu"
    layer_norm: bool = True
    target_mode: str = "residual"
    out_norm_eps: float = 1e-4

__all__ = ["ActorCfg", "CriticCfg", "WorldModelCfg"]
