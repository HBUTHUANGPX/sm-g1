"""Composed SuperMimic learning algorithm.

The Trainer owns state and lifecycle counters.  These operation objects own
only their method groups and forward reads/writes to that Trainer, preserving
the established update order without multiple inheritance or a God Protocol.
"""
from __future__ import annotations

from typing import Any

from ..utils.checkpoint import CheckpointOps
from .operations.actor_critic import ActorCriticOps
from .operations.collection import CollectionOps
from .operations.world_model import WorldModelOps


class _BoundOperations:
    """Bind legacy operation methods to one explicit Trainer owner."""

    def __init__(self, owner: Any) -> None:
        object.__setattr__(self, "_owner", owner)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._owner, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_owner":
            object.__setattr__(self, name, value)
        else:
            setattr(self._owner, name, value)


class SuperMimicAlgorithm:
    """Explicit operation composition for the existing SuperMimic Trainer."""

    def __init__(self, owner: Any) -> None:
        self.owner = owner
        self._collection = _BoundOperations(owner)
        self._world_model = _BoundOperations(owner)
        self._actor_critic = _BoundOperations(owner)
        self._checkpoint = _BoundOperations(owner)
        self._bind_methods(self._collection, CollectionOps)
        self._bind_methods(self._world_model, WorldModelOps)
        self._bind_methods(self._actor_critic, ActorCriticOps)
        self._bind_methods(self._checkpoint, CheckpointOps)

    def checkpoint(self, **kwargs: Any) -> dict[str, Any]:
        return self._checkpoint.checkpoint(**kwargs)

    def save_checkpoint(self, path: Any) -> None:
        return self._checkpoint.save_checkpoint(path)

    def load_checkpoint(self, path: Any, *, restore_rng: bool = True) -> dict[str, Any]:
        return self._checkpoint.load_checkpoint(path, restore_rng=restore_rng)

    def load_weights(self, path: Any) -> None:
        return self._checkpoint.load_weights(path)

    @staticmethod
    def _bind_methods(target: _BoundOperations, operation_type: type) -> None:
        for name, value in operation_type.__dict__.items():
            if name.startswith("__"):
                continue
            if callable(value):
                object.__setattr__(target, name, value.__get__(target, type(target)))

    def __getattr__(self, name: str) -> Any:
        for operation in (
            self._collection,
            self._world_model,
            self._actor_critic,
            self._checkpoint,
        ):
            # Do not ask a missing operation to forward to Trainer while
            # resolving the operation itself; that would recurse through the
            # Trainer compatibility facade.
            if name in operation.__dict__:
                return operation.__dict__[name]
        raise AttributeError(name)


__all__ = ["SuperMimicAlgorithm"]
