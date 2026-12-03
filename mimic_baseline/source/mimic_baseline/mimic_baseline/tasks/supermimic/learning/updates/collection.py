"""Compatibility export for collection algorithm operations."""
from ..algorithms.operations.collection import CollectionOps
CollectionMixin = CollectionOps
__all__ = ["CollectionOps", "CollectionMixin"]
