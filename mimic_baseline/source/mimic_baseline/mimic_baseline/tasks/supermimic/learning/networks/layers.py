"""Original network definitions; parameter registration order is preserved."""
from __future__ import annotations

from collections.abc import Sequence
from torch import nn

def _mlp(
    input_dim: int,
    hidden: Sequence[int],
    output_dim: int,
    *,
    activation: type[nn.Module],
    layer_norm: bool,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = input_dim
    for next_width in hidden:
        layers.append(nn.Linear(width, next_width))
        if layer_norm:
            layers.append(nn.LayerNorm(next_width))
        layers.append(activation())
        width = next_width
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


