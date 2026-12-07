"""Pure feed-forward network building blocks.

Sequential layer registration fixes parameter names and initialization order
for reproducible construction and checkpoint loading.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def activation_type(name: str) -> type[nn.Module]:
    activations = {"elu": nn.ELU, "silu": nn.SiLU, "relu": nn.ReLU, "tanh": nn.Tanh}
    try:
        return activations[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported activation {name!r}") from exc


class MLP(nn.Sequential):
    """Configurable sequential MLP with stable layer registration."""

    def __init__(
        self,
        input_dim: int,
        hidden: Sequence[int],
        output_dim: int,
        *,
        activation: type[nn.Module] = nn.ELU,
        layer_norm: bool = False,
    ) -> None:
        layers: list[nn.Module] = []
        width = input_dim
        for next_width in hidden:
            layers.append(nn.Linear(width, next_width))
            if layer_norm:
                layers.append(nn.LayerNorm(next_width))
            layers.append(activation())
            width = next_width
        layers.append(nn.Linear(width, output_dim))
        super().__init__(*layers)
        self.amp_dtype: torch.dtype | None = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.amp_dtype is not None and input.is_cuda:
            with torch.autocast("cuda", dtype=self.amp_dtype):
                return super().forward(input).float()
        return super().forward(input)
