"""Compatibility export for world-model algorithm operations."""
from ..algorithms.operations.world_model import WorldModelOps


def __getattr__(name: str):
    if name == "WorldModelUpdateMixin":
        return WorldModelOps
    raise AttributeError(name)


__all__ = ["WorldModelOps"]
