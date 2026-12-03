"""Finite compatibility export; implementation lives in updates."""
from .updates.actor_critic import ActorCriticOps

PolicyUpdateMixin = ActorCriticOps

__all__ = ["ActorCriticOps", "PolicyUpdateMixin"]
