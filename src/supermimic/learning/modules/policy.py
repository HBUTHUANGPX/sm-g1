"""Original network definitions; parameter registration order is preserved."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from supermimic.contracts.layouts import TaskLayout
from supermimic.learning.config.networks import ActorCfg
from supermimic.learning.networks.mlp import MLP, activation_type
from supermimic.learning.networks.normalization import RunningNorm
from supermimic.tasks.tracking.mdp import RELATIVE_ORIENTATION_DIM, clip_inference_action, relative_root_orientation


class Policy(nn.Module):
    """Motion encoder and shared deterministic decoder sized by the robot action layout."""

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
        cfg: ActorCfg | None = None,
        layout: TaskLayout,
        ref_q0: torch.Tensor | None = None,
        ref_alpha: torch.Tensor | None = None,
        ref_goal_offset: int = 15,
    ):
        super().__init__()
        if cfg is None:
            cfg = ActorCfg(hidden_dims=tuple(hidden), z_dim=z_dim, use_relative_orientation=actor_relative_orientation)
        z_dim = cfg.z_dim
        if obs_dim <= 0 or goal_dim <= 0 or hist <= 0 or z_dim <= 0:
            raise ValueError("Policy dimensions and history length must be positive")
        if perception_dim < 0:
            raise ValueError(f"perception_dim must be non-negative, got {perception_dim}")
        self.layout = layout
        self.action_limit = cfg.action_limit
        self.action_dim = self.layout.action_dim
        self.obs_dim = int(obs_dim)
        self.goal_dim = int(goal_dim)
        self.hist = int(hist)
        self.z_dim = int(z_dim)
        self.perception_dim = int(perception_dim)
        self.relative_orientation_dim = RELATIVE_ORIENTATION_DIM if cfg.use_relative_orientation else 0
        self.encoder = MLP(
            self.goal_dim,
            cfg.hidden_dims,
            self.z_dim,
            activation=activation_type(cfg.activation),
            layer_norm=cfg.layer_norm,
        )
        self.decoder = MLP(
            self.z_dim + self.obs_dim * self.hist + self.perception_dim + self.relative_orientation_dim,
            cfg.hidden_dims,
            self.action_dim,
            activation=activation_type(cfg.activation),
            layer_norm=cfg.layer_norm,
        )
        with torch.no_grad():
            self.decoder[-1].weight.mul_(cfg.output_weight_scale)
            self.decoder[-1].bias.zero_()
        self.obs_norm = RunningNorm(self.obs_dim)
        self.goal_norm = RunningNorm(self.goal_dim)
        self.perception_norm = RunningNorm(self.perception_dim) if self.perception_dim else None
        self.ref_skip = bool(cfg.ref_skip)
        self.ref_goal_offset = int(ref_goal_offset)
        if self.ref_skip:
            q0_t = (
                torch.zeros(self.action_dim, dtype=torch.float32)
                if ref_q0 is None
                else torch.as_tensor(ref_q0, dtype=torch.float32).detach().clone().reshape(self.action_dim)
            )
            alpha_t = (
                torch.ones(self.action_dim, dtype=torch.float32)
                if ref_alpha is None
                else torch.as_tensor(ref_alpha, dtype=torch.float32).detach().clone().reshape(self.action_dim)
            )
            self.register_buffer("ref_q0", q0_t)
            self.register_buffer("ref_alpha", alpha_t)

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.encoder(self.goal_norm(goal)))

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        perception: torch.Tensor | None = None,
        relative_orientation: torch.Tensor | None = None,
        encoded_goal: torch.Tensor | None = None,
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
        latent = self.encode(goal) if encoded_goal is None else encoded_goal
        observations = self.obs_norm(obs_hist).flatten(-2)
        parts = [latent, observations]
        if self.perception_dim:
            if perception is None:
                raise ValueError(
                    f"this policy was built with perception_dim={self.perception_dim} and requires a perception latent"
                )
            if perception.shape[-1] != self.perception_dim:
                raise ValueError(f"perception must end in {self.perception_dim}, got {tuple(perception.shape)}")
            parts.append(self.perception_norm(perception))
        elif perception is not None:
            raise ValueError("this policy was built without perception")
        if self.relative_orientation_dim:
            if relative_orientation is None or relative_orientation.shape[-1] != self.relative_orientation_dim:
                raise ValueError("this policy requires relative_orientation[...,6]")
            # Current feedback stays outside history and the reference encoder.
            parts.append(relative_orientation)
        elif relative_orientation is not None:
            raise ValueError("this policy was built without relative_orientation")
        action = self.decoder(torch.cat(parts, dim=-1))
        if self.ref_skip:
            q_ref = goal[..., self.ref_goal_offset : self.ref_goal_offset + self.action_dim]
            action = action + (q_ref - self.ref_q0) / self.ref_alpha
        return action

    @torch.no_grad()
    def act_inference(
        self,
        obs_hist,
        goal,
        *,
        state=None,
        reference=None,
        perception=None,
        relative_orientation=None,
    ) -> torch.Tensor:
        """Return a bounded action using clean current orientation feedback."""
        if self.relative_orientation_dim and relative_orientation is None:
            if state is None or reference is None:
                raise ValueError("relative_orientation or both state and reference are required")
            relative_orientation = relative_root_orientation(state[1], reference.now.R)
        action = self(obs_hist, goal, perception, relative_orientation=relative_orientation)
        return clip_inference_action(action, self.action_limit)
