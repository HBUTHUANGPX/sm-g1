"""Small learner-side vector environment contract, independent of Isaac Lab."""
from __future__ import annotations
from typing import Any, Protocol


class ModelBasedVecEnv(Protocol):
    def state(self) -> Any: ...
    def step(self, action: Any) -> dict[str, Any]: ...
    def reset(self, *args: Any, **kwargs: Any) -> Any: ...


__all__ = ["ModelBasedVecEnv"]
