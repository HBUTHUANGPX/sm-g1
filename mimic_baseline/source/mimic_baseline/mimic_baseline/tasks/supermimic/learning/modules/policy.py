"""Original network definitions; parameter registration order is preserved."""
from __future__ import annotations

from collections.abc import Sequence
import torch
from torch import nn
from ...contracts.layouts import TaskLayout
from ...core.mdp import ACT_DIM, RELATIVE_ORIENTATION_DIM
from ..perception import LATENT_DIM, DEPTH_CLIP_M, DepthEncoder
from ..networks.normalization import RunningNorm
from ..networks.mlp import _mlp

class Policy(nn.Module):
    """Motion encoder and shared deterministic 27-action decoder."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        hist: int = 10,
        z_dim: int = 32,
        hidden: Sequence[int] = (2048, 1024, 512, 256),
        perception_dim: int = 0,
        *,
        actor_relative_orientation: bool = False,
        action_dim: int = ACT_DIM,
        layout: TaskLayout | None = None,
    ):
        super().__init__()
        if obs_dim <= 0 or goal_dim <= 0 or hist <= 0 or z_dim <= 0:
            raise ValueError("Policy dimensions and history length must be positive")
        if perception_dim < 0:
            raise ValueError(
                f"perception_dim must be non-negative, got {perception_dim}"
            )
        self.layout = layout or TaskLayout(29, tuple(range(action_dim)), 14)
        self.action_dim = self.layout.action_dim
        self.obs_dim = int(obs_dim)
        self.goal_dim = int(goal_dim)
        self.hist = int(hist)
        self.z_dim = int(z_dim)
        self.perception_dim = int(perception_dim)
        self.relative_orientation_dim = (
            RELATIVE_ORIENTATION_DIM if actor_relative_orientation else 0
        )
        self.encoder = _mlp(
            self.goal_dim,
            hidden,
            self.z_dim,
            activation=nn.ELU,
            layer_norm=False,
        )
        self.decoder = _mlp(
            self.z_dim
            + self.obs_dim * self.hist
            + self.perception_dim
            + self.relative_orientation_dim,
            hidden,
            self.action_dim,
            activation=nn.ELU,
            layer_norm=False,
        )
        with torch.no_grad():
            self.decoder[-1].weight.mul_(0.01)
            self.decoder[-1].bias.zero_()
        self.obs_norm = RunningNorm(self.obs_dim)
        self.goal_norm = RunningNorm(self.goal_dim)
        self.perception_norm = (
            RunningNorm(self.perception_dim) if self.perception_dim else None
        )

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        perception: torch.Tensor | None = None,
        relative_orientation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode an action from proprioceptive history, goal, and perception.

        ``perception`` is the current depth latent. It enters the decoder
        directly rather than being averaged into the history: the latents of
        consecutive frames are nearly identical, so the newest one carries the
        current terrain geometry and the older ones add little.

        In imagination the caller passes the *predicted* latent. Feeding a
        recorded one would leak the true future terrain into the rollout and
        make the actor's imagined return optimistic in exactly the part of the
        state the world model predicts worst.
        """
        latent = torch.tanh(self.encoder(self.goal_norm(goal)))
        observations = self.obs_norm(obs_hist).flatten(-2)
        parts = [latent, observations]
        if self.perception_dim:
            if perception is None:
                raise ValueError(
                    f"this policy was built with perception_dim={self.perception_dim} "
                    "and requires a perception latent"
                )
            if perception.shape[-1] != self.perception_dim:
                raise ValueError(
                    f"perception must end in {self.perception_dim}, "
                    f"got {tuple(perception.shape)}"
                )
            parts.append(self.perception_norm(perception))
        elif perception is not None:
            raise ValueError("this policy was built without perception")
        if self.relative_orientation_dim:
            if (
                relative_orientation is None
                or relative_orientation.shape[-1] != self.relative_orientation_dim
            ):
                raise ValueError("this policy requires relative_orientation[...,6]")
            # Current feedback stays outside history and the reference encoder.
            parts.append(relative_orientation)
        elif relative_orientation is not None:
            raise ValueError("this policy was built without relative_orientation")
        return self.decoder(torch.cat(parts, dim=-1))


class DepthPolicy(Policy):
    """Policy with an independently trained 2 m encoder of raw ERP frames."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        hist: int = 10,
        z_dim: int = 32,
        hidden: Sequence[int] = (2048, 1024, 512, 256),
        perception_dim: int = LATENT_DIM,
        *,
        actor_relative_orientation: bool = False,
    ):
        super().__init__(
            obs_dim,
            goal_dim,
            hist,
            z_dim,
            hidden,
            perception_dim,
            actor_relative_orientation=actor_relative_orientation,
        )
        self.depth_encoder = DepthEncoder(self.perception_dim, clip_m=DEPTH_CLIP_M)

    def encode_perception(
        self, depth: torch.Tensor, valid: torch.Tensor | None = None
    ) -> torch.Tensor:
        return self.depth_encoder(depth, valid)

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        depth: torch.Tensor,
        relative_orientation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return super().forward(
            obs_hist, goal, self.encode_perception(depth), relative_orientation
        )
