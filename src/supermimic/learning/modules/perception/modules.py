"""Optional depth, height and recurrent models."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from supermimic.contracts.layouts import TaskLayout
from supermimic.learning.config.perception import DEFAULT_SENSOR_CFG
from supermimic.learning.modules.critic import Critic
from supermimic.learning.modules.perception.encoders import DepthEncoder, HeightEncoder
from supermimic.learning.modules.policy import Policy
from supermimic.learning.modules.world_model import WorldModel
from supermimic.learning.networks.mlp import MLP
from supermimic.learning.networks.normalization import RunningNorm
from supermimic.math.rotations import yaw_mat
from supermimic.tasks.tracking.recovery import recovery_yaw_mat


class DepthPolicy(Policy):
    """Policy with an independently trained 2 m encoder of raw ERP frames."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        hist: int = 10,
        z_dim: int = 32,
        hidden: Sequence[int] = (2048, 1024, 512, 256),
        perception_dim: int = DEFAULT_SENSOR_CFG.latent_dim,
        *,
        actor_relative_orientation: bool = False,
        layout: TaskLayout,
    ):
        super().__init__(
            obs_dim,
            goal_dim,
            hist,
            z_dim,
            hidden,
            perception_dim,
            actor_relative_orientation=actor_relative_orientation,
            layout=layout,
        )
        self.depth_encoder = DepthEncoder(self.perception_dim, clip_m=DEFAULT_SENSOR_CFG.depth_clip_m)

    def encode_perception(self, depth: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        return self.depth_encoder(depth, valid)

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        depth: torch.Tensor,
        relative_orientation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return super().forward(obs_hist, goal, self.encode_perception(depth), relative_orientation)


class HeightCritic(Critic):
    """Privileged critic accepting raw base, scan and hit inputs on each call."""

    def __init__(
        self,
        base_in_dim: int,
        *,
        world_frame: bool = False,
        scan_dim: int = DEFAULT_SENSOR_CFG.height_scan_dim,
    ):
        if base_in_dim <= 0:
            raise ValueError(f"base_in_dim must be positive, got {base_in_dim}")
        super().__init__(base_in_dim + DEFAULT_SENSOR_CFG.latent_dim)
        self.base_in_dim = int(base_in_dim)
        self.scan_dim = scan_dim
        self.world_frame = bool(world_frame)
        self.in_dim = self.base_in_dim + 2 * self.scan_dim + (6 if self.world_frame else 0)
        self.height_encoder = HeightEncoder(world_frame=self.world_frame, scan_dim=scan_dim)

    def normalization_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_dim:
            raise ValueError(f"critic input must end in {self.in_dim}, got {tuple(x.shape)}")
        widths = (self.base_in_dim, self.scan_dim, self.scan_dim) + ((6,) if self.world_frame else ())
        parts = x.split(widths, dim=-1)
        base, scan, hit = parts[:3]
        orientation = parts[3] if self.world_frame else None
        return torch.cat((base, self.height_encoder(scan, hit, orientation)), dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(self.normalization_features(x))


class RecurrentWorldModel(WorldModel):
    """Predict physical increments and a raw recurrent driver.

    Reuses the physical-only input, target, error and integration contracts of
    ``WorldModel``. Current height/depth features condition the transition; the
    driver is learned through recurrent reconstruction, never normalized by
    physical target statistics or accumulated as a latent residual.
    """

    def __init__(
        self,
        hidden: Sequence[int] = (2048, 2048, 2048),
        target_mode: str = "residual",
        *,
        recovery_enabled: bool = False,
        layout: TaskLayout,
    ):
        nn.Module.__init__(self)
        self.layout = layout
        self.action_dim = layout.action_dim
        if target_mode not in ("residual", "increment"):
            raise ValueError(f"target_mode must be 'residual' or 'increment', got {target_mode!r}")
        self.target_mode = target_mode
        self._heading = recovery_yaw_mat if recovery_enabled else yaw_mat
        # Keep inherited targets/state_error strictly physical-only.
        self.latent_dim = 0
        self.feature_dim = 2 * DEFAULT_SENSOR_CFG.latent_dim
        self.driver_dim = DEFAULT_SENSOR_CFG.latent_dim
        self.in_dim = layout.invariant_dim + 2 * layout.action_dim + layout.xi_dim + self.feature_dim
        self.out_dim = self.layout.state_dim + self.driver_dim
        self.net = MLP(
            self.in_dim,
            hidden,
            self.out_dim,
            activation=nn.SiLU,
            layer_norm=True,
        )
        # A nonzero driver head keeps input/trunk gradients alive on step one.
        nn.init.zeros_(self.net[-1].weight[: self.layout.state_dim])
        nn.init.zeros_(self.net[-1].bias[: self.layout.state_dim])
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.layout.state_dim, eps=1e-4)

    def inputs(
        self,
        S: tuple[torch.Tensor, ...],
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi_n: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        if features.shape[-1] != self.feature_dim:
            raise ValueError(f"features must end in {self.feature_dim}, got {tuple(features.shape)}")
        return torch.cat((super().inputs(S, a, a_prev, xi_n), features), dim=-1)

    def step(
        self,
        S: tuple[torch.Tensor, ...],
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi_n: torch.Tensor,
        features: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        output = self.net(self.in_norm(self.inputs(S, a, a_prev, xi_n, features)))
        physical = output[..., : self.layout.state_dim] * self.out_norm.std() + self.out_norm.mean
        return self._physical_step(S, physical), output[..., self.layout.state_dim :]
