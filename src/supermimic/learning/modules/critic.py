"""Original network definitions; parameter registration order is preserved."""

from __future__ import annotations

import torch
from torch import nn

from supermimic.learning.config.networks import CriticCfg
from supermimic.learning.networks.mlp import MLP, activation_type
from supermimic.learning.networks.normalization import RunningNorm


class Critic(nn.Module):
    """One value network per interface: paper Table A.4 (256, 128)."""

    def __init__(self, in_dim: int, *, cfg: CriticCfg = CriticCfg()):
        super().__init__()
        if in_dim <= 0:
            raise ValueError(f"Critic in_dim must be positive, got {in_dim}")
        self.in_dim = int(in_dim)
        self.net = MLP(
            self.in_dim,
            cfg.hidden_dims,
            1,
            activation=activation_type(cfg.activation),
            layer_norm=cfg.layer_norm,
        )
        self.norm = RunningNorm(self.in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x)).squeeze(-1)
