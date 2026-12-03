"""Compatibility export for actor/critic algorithm operations."""
from ..algorithms.operations.actor_critic import ActorCriticOps
PolicyUpdateMixin = ActorCriticOps
__all__ = ["ActorCriticOps", "PolicyUpdateMixin"]
