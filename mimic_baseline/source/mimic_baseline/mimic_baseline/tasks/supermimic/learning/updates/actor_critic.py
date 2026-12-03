"""Compatibility export for actor/critic algorithm operations."""
from ..algorithms.operations.actor_critic import ActorCriticOps


def __getattr__(name: str):
    if name == "PolicyUpdateMixin":
        return ActorCriticOps
    raise AttributeError(name)


__all__ = ["ActorCriticOps"]
