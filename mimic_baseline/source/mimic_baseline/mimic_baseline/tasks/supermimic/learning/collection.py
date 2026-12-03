"""Finite compatibility export; implementation lives in updates."""
from .updates.collection import CollectionOps

# Compatibility import for legacy callers; production Trainer uses
# ``algorithms.SuperMimicAlgorithm`` and no longer inherits a mixin.
CollectionMixin = CollectionOps

__all__ = ["CollectionOps", "CollectionMixin"]
