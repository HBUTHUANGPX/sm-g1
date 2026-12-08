"""Network settings and checkpoint-compatible action-limit resolution."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

from supermimic.tasks.tracking.mdp import ACTION_LIMIT


@dataclass(frozen=True)
class ActorCfg:
    z_dim: int = 32
    hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
    activation: str = "elu"
    layer_norm: bool = False
    output_weight_scale: float = 0.01
    use_relative_orientation: bool = True
    action_limit: float = ACTION_LIMIT
    ref_skip: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.action_limit, bool) or not math.isfinite(self.action_limit) or self.action_limit <= 0:
            raise ValueError("actor action_limit must be finite and positive")


def checkpoint_action_limit(snapshot: Mapping) -> float:
    """Resolve the actor action limit from supported snapshot layouts."""
    saved_actor = snapshot.get("learning", {}).get("actor", {})
    return ActorCfg(action_limit=saved_actor.get("action_limit", ACTION_LIMIT)).action_limit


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
    rotation_mode: str = "6d"
    out_norm_eps: float = 1e-4


__all__ = ["ActorCfg", "CriticCfg", "WorldModelCfg"]
