"""Compatibility exports for checkpoint utilities."""
from .utils.checkpoint import CheckpointOps, atomic_checkpoint


def __getattr__(name: str):
    if name == "CheckpointMixin":
        return CheckpointOps
    raise AttributeError(name)


__all__ = ["CheckpointOps", "atomic_checkpoint"]
