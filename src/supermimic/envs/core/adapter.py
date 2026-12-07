"""Expose managed observations and pre-autoreset transitions to the learner."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from supermimic.envs.core.manager_based import SuperMimicRLEnv

from torch import Tensor

from supermimic.data.reference import ReferenceBatch
from supermimic.learning.env.vec_env import ObservationBatch, TransitionBatch


class SuperMimicTrainingEnv:
    """Expose model-based transitions without changing ManagerBasedRLEnv.step."""

    def __init__(self, env: SuperMimicRLEnv):
        self.env = env
        self.N = env.num_envs
        self.device = env.device

    def observe(self) -> ObservationBatch:
        return ObservationBatch(
            self.env.obs_state() if hasattr(self.env, "obs_state") else self.state(),
            self.a_prev,
            self.xi,
            self.ep_step,
            self.policy_observation(),
            self.env.obs_buf.get("supermimic_relative_orientation"),
        )

    def set_action_limit(self, limit: float) -> None:
        self.env.action_limit = limit

    def state_dict(self) -> dict[str, Tensor]:
        return {
            name: value.detach().cpu()
            for name in ("bin_G", "bin_w_avg")
            if isinstance(value := getattr(self.env, name, None), Tensor)
        }

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        for name in ("bin_G", "bin_w_avg"):
            target = getattr(self.env, name, None)
            if name in state and isinstance(target, Tensor):
                target.copy_(state[name])

    def state(self) -> tuple[Tensor, ...]:
        return self.env.state()

    @property
    def xi(self) -> Tensor:
        return self.env.xi

    @property
    def a_prev(self) -> Tensor:
        return self.env.a_prev

    @property
    def f(self) -> Tensor:
        return self.env.f

    @property
    def recovery_enabled(self) -> bool:
        return self.env.recovery_enabled

    @property
    def evaluation_profile(self) -> str | None:
        return getattr(self.env, "evaluation_profile", None)

    @property
    def sampler(self):
        return self.env.sampler

    def write_root_link_velocity(self, velocity: Tensor, env_ids: Tensor) -> None:
        self.env.write_root_link_velocity(velocity, env_ids)

    @property
    def reference(self):
        return self.env.reference

    def reference_address(self) -> tuple[Tensor, Tensor]:
        return self.env.reference_address()

    def reference_batch(self, goal_frames: int = 0, bodies: bool = False) -> ReferenceBatch:
        return self.env.reference_batch(goal_frames=goal_frames, bodies=bodies)

    @property
    def ep_step(self) -> Tensor:
        return self.env.episode_length_buf

    def step(self, action: Tensor) -> TransitionBatch:
        self.env.step(action)
        return self.env.transition

    def policy_observation(self) -> Tensor:
        return self.env.obs_buf["supermimic_obs"]

    def policy_relative_orientation(self) -> Tensor:
        return self.env.obs_buf["supermimic_relative_orientation"]

    def reset(self, env_ids=None, frames=None):
        if frames is not None:
            return self.env.reset_frames(env_ids, frames)
        return self.env.reset(env_ids=env_ids)

    def close(self) -> None:
        self.env.close()
