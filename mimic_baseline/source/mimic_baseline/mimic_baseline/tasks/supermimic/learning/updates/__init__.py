"""Compatibility exports for algorithm operation components."""
from ..algorithms.operations import ActorCriticOps, CollectionOps, WorldModelOps


def __getattr__(name: str):
    aliases = {
        "PolicyUpdateMixin": ActorCriticOps,
        "CollectionMixin": CollectionOps,
        "WorldModelUpdateMixin": WorldModelOps,
    }
    if name in aliases:
        return aliases[name]
    raise AttributeError(name)


__all__ = ["ActorCriticOps", "CollectionOps", "WorldModelOps"]
