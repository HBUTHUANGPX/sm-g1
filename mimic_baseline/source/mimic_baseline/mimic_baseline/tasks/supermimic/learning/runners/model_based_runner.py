"""Thin lifecycle runner for a composed SuperMimic algorithm."""
from __future__ import annotations
from typing import Any


class ModelBasedRunner:
    def __init__(self, algorithm: Any) -> None:
        self.algorithm = algorithm

    def learn(self, *, refill_replay: bool = True) -> None:
        self.algorithm.train(refill_replay=refill_replay)


__all__ = ["ModelBasedRunner"]
