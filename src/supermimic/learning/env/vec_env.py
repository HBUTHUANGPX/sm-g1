"""Tensor contracts exchanged between the simulator adapter and learner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NotRequired, Protocol, TypedDict

from torch import Tensor

from supermimic.data.reference import ReferenceBatch


@dataclass(frozen=True)
class ObservationBatch:
    state: tuple[Tensor, ...]
    previous_action: Tensor
    xi: Tensor
    episode_step: Tensor
    policy_observation: Tensor | None = None
    relative_orientation: Tensor | None = None


class TransitionBatch(TypedDict):
    s: Tensor
    s1: Tensor
    a: Tensor
    a_prev: Tensor
    xi: Tensor
    ep_step: Tensor
    ref_id: Tensor
    ref_phase: Tensor
    scene_id: Tensor
    r: Tensor
    term: Tensor
    done: Tensor
    f: NotRequired[Tensor]
    terms: NotRequired[dict[str, Tensor]]
    recovery_role: NotRequired[Tensor]


class ModelBasedVecEnv(Protocol):
    @property
    def recovery_enabled(self) -> bool: ...

    def observe(self) -> ObservationBatch: ...

    def step(self, action: Tensor) -> TransitionBatch: ...

    def reference_address(self) -> tuple[Tensor, Tensor]: ...

    def state_dict(self) -> dict[str, Tensor]: ...

    def load_state_dict(self, state: dict[str, Tensor]) -> None: ...


class PlannedReferenceEnv(ModelBasedVecEnv, Protocol):
    def reference_batch(self, goal_frames: int = 0, bodies: bool = False) -> ReferenceBatch: ...


__all__ = ["ModelBasedVecEnv", "ObservationBatch", "TransitionBatch", "PlannedReferenceEnv"]
