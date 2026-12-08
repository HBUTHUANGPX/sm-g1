"""Original network definitions; parameter registration order is preserved."""

from __future__ import annotations

import torch
from torch import nn


class RunningNorm(nn.Module):
    """Running per-feature normalizer with source-compatible statistics.

    ``count`` is a float buffer so it is serialized with the model. Statistics
    stop changing at ``max_count``; the freeze decision is tensor-side, avoiding
    an implicit device synchronization in the update path.
    """

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        if dim <= 0:
            raise ValueError(f"RunningNorm dim must be positive, got {dim}")
        self.dim = int(dim)
        self.max_count = float(max_count)
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(self.dim))
        self.register_buffer("var", torch.ones(self.dim))
        self.register_buffer("count", torch.zeros(()))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x = x.detach().reshape(-1, self.dim).to(dtype=self.mean.dtype)
        n = x.shape[0]

        batch_mean = x.mean(0)
        batch_var = x.var(0, unbiased=False)
        self.update_moments(batch_mean, batch_var, n)

    @torch.no_grad()
    def update_moments(
        self,
        batch_mean: torch.Tensor,
        batch_var: torch.Tensor,
        batch_count: int | torch.Tensor,
    ) -> None:
        """Merge already-pooled fresh moments into the running statistics."""
        batch_mean = batch_mean.detach().to(device=self.mean.device, dtype=self.mean.dtype)
        batch_var = batch_var.detach().to(device=self.mean.device, dtype=self.mean.dtype)
        n = (
            batch_count.to(device=self.mean.device, dtype=self.mean.dtype)
            if torch.is_tensor(batch_count)
            else self.mean.new_full((), float(batch_count))
        )
        total = self.count + n
        delta = batch_mean - self.mean
        candidate_mean = self.mean + delta * (n / total)
        candidate_var = (self.var * self.count + batch_var * n + delta.square() * (self.count * n / total)) / total
        # Match the source's "stop after a batch that crosses max_count" rule.
        active = self.count < self.max_count
        self.mean.copy_(torch.where(active, candidate_mean, self.mean))
        self.var.copy_(torch.where(active, candidate_var, self.var))
        self.count.copy_(torch.where(active, total, self.count))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std()

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)
