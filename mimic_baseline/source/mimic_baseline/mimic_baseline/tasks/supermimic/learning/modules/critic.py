"""Original network definitions; parameter registration order is preserved."""
from __future__ import annotations

import torch
from torch import nn
from ..perception import LATENT_DIM, HEIGHT_SCAN_DIM, HeightEncoder
from ..networks.normalization import RunningNorm
from ..networks.mlp import _mlp

class Critic(nn.Module):
    """One value network per interface: paper Table A.4 (256, 128)."""

    def __init__(self, in_dim: int):
        super().__init__()
        if in_dim <= 0:
            raise ValueError(f"Critic in_dim must be positive, got {in_dim}")
        self.in_dim = int(in_dim)
        self.net = _mlp(
            self.in_dim,
            (256, 128),
            1,
            activation=nn.ELU,
            layer_norm=False,
        )
        self.norm = RunningNorm(self.in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(self.norm(x)).squeeze(-1)


class HeightCritic(Critic):
    """Privileged critic accepting raw base, scan and hit inputs on each call."""

    def __init__(
        self,
        base_in_dim: int,
        *,
        world_frame: bool = False,
        scan_dim: int = HEIGHT_SCAN_DIM,
    ):
        if base_in_dim <= 0:
            raise ValueError(f"base_in_dim must be positive, got {base_in_dim}")
        super().__init__(base_in_dim + LATENT_DIM)
        self.base_in_dim = int(base_in_dim)
        self.scan_dim = scan_dim
        self.world_frame = bool(world_frame)
        self.in_dim = (
            self.base_in_dim + 2 * self.scan_dim + (6 if self.world_frame else 0)
        )
        self.height_encoder = HeightEncoder(
            world_frame=self.world_frame, scan_dim=scan_dim
        )

    def normalization_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_dim:
            raise ValueError(
                f"critic input must end in {self.in_dim}, got {tuple(x.shape)}"
            )
        widths = (self.base_in_dim, self.scan_dim, self.scan_dim) + (
            (6,) if self.world_frame else ()
        )
        parts = x.split(widths, dim=-1)
        base, scan, hit = parts[:3]
        orientation = parts[3] if self.world_frame else None
        return torch.cat((base, self.height_encoder(scan, hit, orientation)), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(self.normalization_features(x))
