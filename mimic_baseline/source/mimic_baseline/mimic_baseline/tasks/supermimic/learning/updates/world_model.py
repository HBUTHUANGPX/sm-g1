"""Compatibility export for world-model algorithm operations."""
from ..algorithms.operations.world_model import WorldModelOps
WorldModelUpdateMixin = WorldModelOps
__all__ = ["WorldModelOps", "WorldModelUpdateMixin"]
