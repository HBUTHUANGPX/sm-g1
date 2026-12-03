"""Compatibility exports for algorithm operation components."""
from ..algorithms.operations import (
    ActorCriticOps,
    CollectionOps,
    WorldModelOps,
)
PolicyUpdateMixin = ActorCriticOps
CollectionMixin = CollectionOps
WorldModelUpdateMixin = WorldModelOps

__all__ = [
    "ActorCriticOps", "PolicyUpdateMixin", "CollectionOps", "CollectionMixin",
    "WorldModelOps", "WorldModelUpdateMixin",
]
