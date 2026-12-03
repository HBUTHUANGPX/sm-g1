"""Fixed-size GPU replay with episode-aware windows and start histories.

The storage layout is ``[time, env]``. In-place insertion avoids host transfers,
and sampling indexes the current logical age range so slots overwritten by the
ring are never presented as future states. The ring traversal follows the
reviewed MIT reference, with task-layout dimensions and stricter overwrite
clamping. Historical default dimensions remain for legacy callers.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from mimic_baseline.tasks.supermimic.contracts.layouts import TaskLayout
import torch.distributed as dist

from mimic_baseline.tasks.supermimic.core.mdp import ACT_DIM
from mimic_baseline.tasks.supermimic.learning.modules.perception import (
    DEPTH_SHAPE,
    HEIGHT_SCAN_DIM,
)


from .schema import Fields, PERCEPTION_FIELDS, RECURRENT_FIELDS, NoPMGDecisionSeeds, NoMixedReplayCandidates, fields_for_layout
from . import indexing, sampling

class ReplayBuffer:
    """One-device ring buffer whose time windows have explicit semantics."""

    def __init__(
        self,
        steps: int,
        num_envs: int,
        device: str | torch.device,
        *,
        perception: bool = False,
        recurrent: bool = False,
        burn_in: int = 16,
        camera_capacity: int = 6,
        distributed: bool = False,
        recovery_enabled: bool = False,
        scan_dim: int = HEIGHT_SCAN_DIM,
        reference: object | None = None,
        pmg_fraction: float = 0.0,
        action_dim: int = ACT_DIM,
        layout: TaskLayout | None = None,
    ):
        if steps <= 0 or num_envs <= 0:
            raise ValueError(
                f"steps and num_envs must be positive, got {steps}, {num_envs}"
            )
        self.T = int(steps)
        self.N = int(num_envs)
        self.device = torch.device(device)
        self.perception = bool(perception)
        self.recurrent = bool(recurrent)
        self.burn_in = int(burn_in)
        self.camera_capacity = int(camera_capacity)
        self.distributed = bool(distributed)
        self.recovery_enabled = bool(recovery_enabled)
        if isinstance(scan_dim, bool) or not isinstance(scan_dim, int) or scan_dim <= 0:
            raise ValueError("scan_dim must be a positive integer")
        self.scan_dim = scan_dim
        if self.recurrent and (
            not self.perception or self.burn_in < 1 or self.camera_capacity < 1
        ):
            raise ValueError(
                "recurrent replay needs perception and positive history lengths"
            )
        self.ptr = 0
        self.size = 0
        self._schema_checked = False
        self._generation = 0
        # One entry per consumer keeps repeated WM updates cheap and bounds
        # memory when the caller replaces its probability tensor each iteration.
        self._sampling_cache: dict[
            str, tuple[tuple, torch.Tensor, tuple[torch.Tensor, ...], torch.Tensor]
        ] = {}
        self.sampling_metrics: dict[str, torch.Tensor] = {}

        # This is the only replay allocation; insertion and sampling reuse it.
        self.layout = layout or TaskLayout(29, tuple(range(action_dim)), 14)
        schema = fields_for_layout(self.layout)
        action_dim = self.layout.action_dim
        self.action_dim = action_dim
        for name in ("s", "s1"):
            schema[name] = ((self.layout.state_dim,), torch.float32)
        schema["xi"] = ((self.layout.xi_dim,), torch.float32)
        for name in ("a", "a_prev"):
            schema[name] = ((action_dim,), torch.float32)
        if self.recovery_enabled:
            schema["recovery_role"] = ((), torch.bool)
        self._perception_fields = tuple(
            name
            for name in PERCEPTION_FIELDS
            if not self.recurrent or name not in ("depth", "depth1")
        )
        if self.perception:
            schema.update(
                {name: PERCEPTION_FIELDS[name] for name in self._perception_fields}
            )
            for name in ("scan", "scan1", "hit", "hit1"):
                schema[name] = ((self.scan_dim,), PERCEPTION_FIELDS[name][1])
        if self.recurrent:
            schema.update(RECURRENT_FIELDS)
        self.data: dict[str, torch.Tensor] = {
            name: torch.empty((self.T, self.N, *tail), dtype=dtype, device=self.device)
            for name, (tail, dtype) in schema.items()
        }
        self._fields = tuple(schema)
        self.reference = None
        self.pmg_fraction = 0.0
        self._pmg_goal_frames = 10
        self._decision_cache = None
        if reference is not None:
            self.attach_pmg(reference, pmg_fraction)
        elif pmg_fraction != 0.0:
            raise ValueError("pmg_fraction requires a PMG reference")

    def attach_pmg(
        self, reference, actor_fraction, goal_frames=10, capture_steps=5
    ) -> None:
        """Attach ownership/routing before collection; static-off storage is unchanged."""
        if self.size:
            raise RuntimeError("attach_pmg requires an empty buffer")
        if reference is None or not 0.0 <= actor_fraction <= 1.0 or goal_frames < 0:
            raise ValueError(
                "PMG requires a reference, actor_fraction in [0,1], and nonnegative goal_frames"
            )
        self.reference = reference
        self.pmg_fraction = float(actor_fraction)
        self._pmg_goal_frames = int(goal_frames)
        self._pmg_capture_steps = int(capture_steps)
        if "generated_source" not in self.data:
            self.data["generated_source"] = torch.empty(
                (self.T, self.N), device=self.device, dtype=torch.bool
            )
            self.data["policy_obs"] = torch.empty(
                (self.T, self.N, 64 + self.action_dim),
                device=self.device,
                dtype=torch.float32,
            )
        for name, tail, dtype in (
            ("decision_ref_id", (), torch.long),
            ("decision_ref_phase", (), torch.long),
            ("pmg_decision", (), torch.bool),
            ("task_command", (2,), torch.float32),
        ):
            if name not in self.data:
                self.data[name] = torch.empty(
                    (self.T, self.N, *tail), device=self.device, dtype=dtype
                )
        if self.perception and "depth" not in self.data:
            self.data["depth"] = torch.empty(
                (self.T, self.N, *DEPTH_SHAPE), device=self.device, dtype=torch.float16
            )
        self._fields = tuple(self.data)
        self._schema_checked = False
        self._sampling_cache.clear()
        self._decision_cache = None

    @torch.no_grad()
    def clear(self) -> None:
        """Release replay owners explicitly; environment resets never call this."""
        if self.reference is not None and self.size:
            rows = self._rows_for_ages(torch.arange(self.size, device=self.device))
            self.reference.release(self.data["ref_id"][rows])
            self.reference.release(
                self.data["decision_ref_id"][rows][self.data["pmg_decision"][rows]]
            )
        self.ptr = self.size = 0
        self._schema_checked = False
        self._generation += 1
        self._sampling_cache.clear()
        self.sampling_metrics.clear()
        self._decision_cache = None

    def close(self) -> None:
        self.clear()

    @property
    def steps(self) -> int:
        return self.T

    @property
    def num_envs(self) -> int:
        return self.N

    def __len__(self) -> int:
        return self.size

    def _check_transition(self, out: Mapping[str, torch.Tensor]) -> None:
        for name in self._fields:
            tail = self.data[name].shape[2:]
            if name not in out:
                raise KeyError(f"replay transition is missing '{name}'")
            value = out[name]
            expected = (self.N, *tail)
            if not torch.is_tensor(value) or tuple(value.shape) != expected:
                actual = (
                    tuple(value.shape)
                    if torch.is_tensor(value)
                    else type(value).__name__
                )
                raise ValueError(
                    f"replay field '{name}' must have shape {expected}, got {actual}"
                )
            if value.device != self.device:
                raise RuntimeError(
                    f"replay field '{name}' is on {value.device}, expected {self.device}"
                )

    @torch.no_grad()
    def add(self, out: Mapping[str, torch.Tensor]) -> None:
        """Insert one vectorized transition for every environment."""
        if not self._schema_checked:
            self._check_transition(out)
            self._schema_checked = True
        if self.reference is not None:
            self.reference.retain(out["ref_id"])
            self.reference.retain(out["decision_ref_id"][out["pmg_decision"]])
            if self.size == self.T:
                self.reference.release(self.data["ref_id"][self.ptr])
                self.reference.release(
                    self.data["decision_ref_id"][self.ptr][
                        self.data["pmg_decision"][self.ptr]
                    ]
                )
        for name in self._fields:
            self.data[name][self.ptr].copy_(out[name], non_blocking=True)
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)
        self._generation += 1
        self._sampling_cache.clear()
        self.sampling_metrics.clear()
        self._decision_cache = None

    def _decision_candidates(self) -> torch.Tensor:
        if self.reference is None:
            raise RuntimeError("decision seeds require attach_pmg")
        if self._decision_cache is None:
            ages = torch.arange(self.size, device=self.device)
            rows = self._rows_for_ages(ages) if self.size else ages
            steps = self.data["ep_step"][rows]
            eligible = self.data["pmg_decision"][rows]
            if self.recurrent:
                required = max(self.burn_in, self.camera_capacity - 1)
                eligible &= (steps <= ages[:, None]) | (ages[:, None] >= required)
                capture_step = (
                    (steps.long() - self.data["camera_lag"][rows].long()).clamp_min(0)
                    // self._pmg_capture_steps
                ) * self._pmg_capture_steps
                eligible &= steps - capture_step <= ages[:, None]
            self._decision_cache = eligible.flatten().nonzero(as_tuple=False).flatten()
        return self._decision_cache

    def pmg_decision_count(self) -> int:
        """Cached candidate cardinality; no scalar GPU reduction or invented seed."""
        return 0 if self.reference is None else self._decision_candidates().numel()

    def _rows_for_ages(self, ages: torch.Tensor) -> torch.Tensor:
        return indexing.rows_for_ages(ages, T=self.T, ptr=self.ptr, size=self.size)

    def _gather(self, fields: tuple[str, ...], rows: torch.Tensor, envs: torch.Tensor) -> dict[str, torch.Tensor]:
        return indexing.gather(fields, rows, envs, data=self.data)

    def _burnin(self, age: torch.Tensor, env: torch.Tensor, ep_step: torch.Tensor) -> dict[str, torch.Tensor]:
        return indexing.burnin(age, env, ep_step, _gather=self._gather, _rows_for_ages=self._rows_for_ages, burn_in=self.burn_in, device=self.device)

    def sampling_scale(self, kind: str) -> torch.Tensor:
        """Legacy rank target-mass metadata for the most recent weighted draw.

        Losses must use the returned per-sample sampling_weight instead: the
        locally capped proposal need not be proportional to the global target.
        Insertion clears these values; call after sampling, before the next add.
        """
        consumer = {"wm": "wm", "actor": "actor", "windows": "wm", "starts": "actor"}[
            kind
        ]
        return self.sampling_metrics[f"Sampling/{consumer}_loss_scale"]

    def _weighted_logical(self, B: int, kind: str, window: int, motion: object, probabilities: torch.Tensor, generator: torch.Generator | None) -> tuple[torch.Tensor, torch.Tensor]:
        return sampling.weighted_logical(B, kind, window, motion, probabilities, generator, _generation=self._generation, _motion_clip_end=self._motion_clip_end, _rows_for_ages=self._rows_for_ages, _sampling_cache=self._sampling_cache, burn_in=self.burn_in, camera_capacity=self.camera_capacity, data=self.data, device=self.device, distributed=self.distributed, recurrent=self.recurrent, sampling_metrics=self.sampling_metrics, size=self.size)

    def _require_mixed_support(self, ready, message):
        return sampling.require_mixed_support(ready, message, device=self.device)

    def _mixed_logical(self, B, kind, window, horizon, motion, probabilities, generator, *, decision_only=False, decision_weight=None):
        return sampling.mixed_logical(B, kind, window, horizon, motion, probabilities, generator, decision_only=decision_only, decision_weight=decision_weight, _decision_candidates=self._decision_candidates, _generation=self._generation, _motion_clip_end=self._motion_clip_end, _pmg_goal_frames=self._pmg_goal_frames, _require_mixed_support=self._require_mixed_support, _rows_for_ages=self._rows_for_ages, _sampling_cache=self._sampling_cache, burn_in=self.burn_in, camera_capacity=self.camera_capacity, data=self.data, device=self.device, distributed=self.distributed, pmg_fraction=self.pmg_fraction, recurrent=self.recurrent, sampling_metrics=self.sampling_metrics, size=self.size)

    def _mixed_clip_mask(self, out, motion):
        return indexing.mixed_clip_mask(out, motion, _motion_clip_end=self._motion_clip_end)

    @torch.no_grad()
    def sample_windows(
        self,
        B: int,
        k: int,
        generator: torch.Generator | None = None,
        *,
        motion: object | None = None,
        bin_probabilities: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample ``B`` contiguous ``k``-transition windows.

        A terminal transition is valid; transitions after it are masked. Ages are
        always drawn from the current logical range, so a window cannot splice an
        overwritten ring slot into its future. Perception fields have the same
        [B, k] leading dimensions as s/s1; the *1 fields are pre-reset targets.
        Optional bin probabilities weight eligible starts, with a per-candidate
        cap of eight times local uniform. This path also masks clip boundaries
        and returns [B] sampling_weight for the per-window loss before averaging.
        """
        if B <= 0 or k <= 0:
            raise ValueError(f"B and k must be positive, got {B}, {k}")
        if self.reference is not None:
            self._require_mixed_support(
                self.size >= k, "mixed replay window unavailable on at least one rank"
            )
        if self.size < k:
            raise RuntimeError(
                f"replay has {self.size} transitions but a {k}-transition "
                f"window is required"
            )
        if self.reference is not None:
            logical, mixed_weight = self._mixed_logical(
                B, "windows", k, 0, motion, bin_probabilities, generator
            )
            t0, env = logical // self.N, logical % self.N
        elif bin_probabilities is not None:
            logical, importance = self._weighted_logical(
                B, "windows", k, motion, bin_probabilities, generator
            )
            t0, env = logical // self.N, logical % self.N
        elif self.recurrent:
            ages0 = torch.arange(self.size - k + 1, device=self.device)
            episode_steps = self.data["ep_step"][self._rows_for_ages(ages0)]
            eligible = (episode_steps <= ages0[:, None]) | (
                ages0[:, None] >= self.burn_in
            )
            logical = torch.multinomial(
                eligible.flatten().float(), B, replacement=True, generator=generator
            )
            t0, env = logical // self.N, logical % self.N
        else:
            t0 = torch.randint(
                0, self.size - k + 1, (B,), device=self.device, generator=generator
            )
            env = torch.randint(
                0, self.N, (B,), device=self.device, generator=generator
            )
        ages = t0[:, None] + torch.arange(k, device=self.device)[None]
        rows = self._rows_for_ages(ages)
        envs = env[:, None].expand_as(rows)
        fields = ["s", "s1", "a", "a_prev", "xi", "f", "ep_step", "done"]
        if self.reference is not None:
            fields.extend(
                ("ref_id", "ref_phase", "scene_id", "generated_source", "policy_obs")
            )
        if self.recovery_enabled:
            fields.append("recovery_role")
        if self.perception:
            fields.extend(self._perception_fields)
        if self.recurrent:
            fields.extend(("clean_depth", "clean_depth1"))
        out = self._gather(tuple(fields), rows, envs)
        if self.recurrent:
            out["burnin"] = self._burnin(t0, env, out["ep_step"][:, 0])

        # Transition j is alive iff none of transitions 0..j-1 ended an episode.
        if k == 1:
            mask = torch.ones((B, 1), dtype=torch.float32, device=self.device)
        else:
            prefix = torch.cumprod(1.0 - out["done"][:, :-1].float(), dim=1)
            mask = torch.cat(
                (torch.ones((B, 1), dtype=prefix.dtype, device=self.device), prefix),
                dim=1,
            )
        if self.reference is not None:
            out["sampling_weight"] = mixed_weight
            if bin_probabilities is not None:
                mask *= self._mixed_clip_mask(out, motion)
        elif bin_probabilities is not None:
            out["sampling_weight"] = importance[motion.frame_bin[out["f"][:, 0]]]
            clips = motion.clip_id[out["f"]]
            end = motion.clip_end[clips[:, :1]]
            in_clip = (clips == clips[:, :1]) & (out["f"] < end)
            mask *= in_clip.float().cumprod(dim=1)
        out["mask"] = mask
        return out

    def _motion_clip_end(self, motion: object, frames: torch.Tensor) -> torch.Tensor:
        return indexing.motion_clip_end(motion, frames, device=self.device)

    @torch.no_grad()
    def sample_starts(
        self,
        B: int,
        hist: int,
        horizon: int,
        motion: object,
        generator: torch.Generator | None = None,
        *,
        bin_probabilities: torch.Tensor | None = None,
        decision_only: bool = False,
        decision_weight: torch.Tensor | float | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Sample policy seeds and padded observation histories.

        The newest history element is the seed state. Going backward is clamped by
        both the current episode length and available ring age; a short episode
        therefore repeats its first state rather than reading a previous episode
        or an overwritten slot. Legacy seeds leave at least ``horizon`` reference
        frames inside their clip. Weighted seeds only require ``f < clip_end``;
        the caller MUST mask imagination and critic targets at that clip end.
        Their [B] sampling_weight multiplies each actor return and critic MSE
        before averaging; do not also multiply by sampling_scale.
        decision_weight supplies an already aggregated per-rank decision weight;
        the caller then owns the global count collective and empty-rank routing.
        """
        if B <= 0 or hist <= 0 or horizon < 0:
            raise ValueError(
                f"B and hist must be positive and horizon non-negative, "
                f"got {B}, {hist}, {horizon}"
            )
        if self.reference is not None and not decision_only:
            self._require_mixed_support(
                self.size > 0, "mixed replay is empty on at least one rank"
            )
        if self.size == 0:
            if decision_only and self.reference is not None:
                raise NoPMGDecisionSeeds("no generated decision seeds; replay is empty")
            raise RuntimeError(
                "replay is empty after cold start/resume; collect warmup transitions first"
            )

        if decision_only and self.reference is None:
            raise RuntimeError("decision_only requires attach_pmg")
        if self.reference is not None:
            logical, mixed_weight = self._mixed_logical(
                B,
                "starts",
                1,
                horizon,
                motion,
                bin_probabilities,
                generator,
                decision_only=decision_only,
                decision_weight=decision_weight,
            )
        elif bin_probabilities is not None:
            logical, importance = self._weighted_logical(
                B, "starts", 1, motion, bin_probabilities, generator
            )
        else:
            ages = torch.arange(self.size, device=self.device)
            rows = self._rows_for_ages(ages)
            envs = torch.arange(self.N, device=self.device)[None, :].expand(
                self.size, self.N
            )
            candidate_rows = rows[:, None].expand(self.size, self.N)
            frames = self.data["f"][candidate_rows, envs]
            clip_end = self._motion_clip_end(motion, frames)
            eligible = frames + horizon <= clip_end
            if self.recurrent:
                episode_steps = self.data["ep_step"][candidate_rows, envs]
                required = max(self.burn_in, self.camera_capacity - 1)
                eligible &= (episode_steps <= ages[:, None]) | (
                    ages[:, None] >= required
                )
            eligible = eligible.reshape(-1).to(torch.float32)

            # Reusing eligible candidates is GPU-side and avoids an unbounded Python
            # rejection loop or a data-dependent nonzero allocation.
            try:
                logical = torch.multinomial(
                    eligible, B, replacement=True, generator=generator
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"no replay start has {horizon} reference frames left before its clip end"
                ) from exc
        age = logical // self.N
        env = logical % self.N
        seed_rows = self._rows_for_ages(age)
        fields = ("s", "a_prev", "f", "xi", "ep_step")
        if self.reference is not None:
            fields += ("generated_source", "policy_obs")
        if self.recovery_enabled:
            fields += ("recovery_role",)
        seed = self._gather(
            fields + ("ref_id", "ref_phase", "scene_id"), seed_rows, env
        )
        if self.reference is not None:
            seed["sampling_weight"] = mixed_weight
            if decision_only:
                seed.update(
                    self._gather(
                        (
                            "decision_ref_id",
                            "decision_ref_phase",
                            "pmg_decision",
                            "task_command",
                        ),
                        seed_rows,
                        env,
                    )
                )
                seed["command"] = seed["task_command"]
        elif bin_probabilities is not None:
            seed["sampling_weight"] = importance[motion.frame_bin[seed["f"]]]
        if self.perception and (not self.recurrent or self.reference is not None):
            # The seed's own depth frame, so imagination starts from the latent
            # of the frame the policy actually saw at that step.
            seed.update(self._gather(("depth",), seed_rows, env))
        if self.recurrent:
            seed.update(
                self._gather(
                    ("clean_depth", "scan", "hit", "camera_lag"), seed_rows, env
                )
            )
            seed["burnin"] = self._burnin(age, env, seed["ep_step"])
            camera_back = torch.arange(
                self.camera_capacity - 1, -1, -1, device=self.device
            )
            camera_back = torch.minimum(
                camera_back[None], torch.minimum(age, seed["ep_step"].long())[:, None]
            )
            camera_rows = self._rows_for_ages(age[:, None] - camera_back)
            seed["camera_frames"] = self.data["camera_frame"][camera_rows, env[:, None]]
            if decision_only:
                capture_step = (
                    (seed["ep_step"].long() - seed["camera_lag"].long()).clamp_min(0)
                    // self._pmg_capture_steps
                ) * self._pmg_capture_steps
                capture_age = seed["ep_step"].long() - capture_step
                captured = self._rows_for_ages(age - capture_age)
                seed["capture_state"] = self.data["s"][captured, env]
                seed["capture_age"] = capture_age

        back = torch.arange(hist - 1, -1, -1, device=self.device, dtype=torch.long)
        ep_step = seed["ep_step"].long()
        back = torch.minimum(back[None, :], ep_step[:, None])
        back = torch.minimum(back, age[:, None])
        hist_rows = self._rows_for_ages(age[:, None] - back)
        hist_envs = env[:, None].expand_as(hist_rows)
        history = self._gather(fields, hist_rows, hist_envs)
        return seed, history
