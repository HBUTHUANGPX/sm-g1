"""Finite compatibility export; implementation lives in updates."""
from .updates.world_model import WorldModelOps

WorldModelUpdateMixin = WorldModelOps

__all__ = ["WorldModelOps", "WorldModelUpdateMixin"]
