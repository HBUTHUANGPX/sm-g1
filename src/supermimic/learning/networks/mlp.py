"""Pure feed-forward network building blocks.

The layer ordering matches the historical ``_mlp`` helper exactly so moving
model ownership does not alter parameter names, initialization, or checkpoints.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch import nn


def activation_type(name: str) -> type[nn.Module]:
    activations = {"elu": nn.ELU, "silu": nn.SiLU, "relu": nn.ReLU, "tanh": nn.Tanh}
    try:
        return activations[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported activation {name!r}") from exc


class MLP(nn.Sequential):
    """Configurable sequential MLP with the legacy layer layout."""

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
