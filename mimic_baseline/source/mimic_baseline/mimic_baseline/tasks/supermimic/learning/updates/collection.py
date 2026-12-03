"""Compatibility export for collection algorithm operations."""
from ..algorithms.operations.collection import CollectionOps


def __getattr__(name: str):
    if name == "CollectionMixin":
        return CollectionOps
    raise AttributeError(name)


__all__ = ["CollectionOps"]
