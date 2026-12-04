"""Shared network-action range for simulation, imagination and deployment."""

import torch


ACTION_LIMIT = 20.0


def clip_action(action: torch.Tensor, limit: float = ACTION_LIMIT) -> torch.Tensor:
    """Bound the command without changing values or gradients inside the range."""
    return action.clamp(-limit, limit)


def clip_inference_action(action: torch.Tensor, limit: float) -> torch.Tensor:
    """Bound finite commands and preserve failures for active-row validation."""
    return torch.where(torch.isfinite(action), clip_action(action, limit), action)
