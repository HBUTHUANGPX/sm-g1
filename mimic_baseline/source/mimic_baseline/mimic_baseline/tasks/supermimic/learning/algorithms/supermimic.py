"""Model-based tracking algorithm and its optimizer state."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
import math
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ...core.action_bounds import clip_action
from ...core.mdp import relative_root_orientation
from ...core.recovery import remaining_protection
from ...data.reference import ReferenceBatch
from ..config import SuperMimicAlgCfg
from ..utils.restore import check_module, check_optimizer, counter
from ..env.vec_env import ModelBasedVecEnv
from ..utils.tensor import _as_modules


@dataclass
class ImaginationStart:
    seed: dict[str, torch.Tensor]
    state: tuple[torch.Tensor, ...]
    normalized_xi: torch.Tensor
    plan_ids: torch.Tensor
    phases: torch.Tensor
    reference: ReferenceBatch
    goal: torch.Tensor
    history: torch.Tensor


@dataclass
class ImaginedTrajectory:
    states: list[tuple[torch.Tensor, ...]]
    actions: list[torch.Tensor]
    previous_actions: list[torch.Tensor]
    goals: list[torch.Tensor]
    context: Any
    clip_counts: list[torch.Tensor]
    action_maxima: list[torch.Tensor]


@dataclass
class ImaginedReturns:
    rewards: torch.Tensor
    termination: torch.Tensor
    valid: torch.Tensor
    bodies: tuple[torch.Tensor, ...] | None
    survival_at_step: torch.Tensor
    survival: torch.Tensor
    tail_value: torch.Tensor
    discounted_reward: torch.Tensor
    bootstrap: torch.Tensor
    total: torch.Tensor


class SuperMimicAlgorithm:
    """Own replay, model parameters, optimizer state and rollout histories."""

    def __init__(self, env: ModelBasedVecEnv, buffer, mdp, world_model, policy, critic,
                 unflatten_state, normalize_xi, cfg: SuperMimicAlgCfg, *,
                 device, logger, profiler, cuda_cache, distributed=None,
                 physics_health=None, optimizers=None):
        self.cfg = cfg
        self.device = torch.device(device)
        self.env = env
        self.buffer = buffer
        self.mdp = mdp
        self.motion = mdp.motion
        self.reference = mdp.reference
        self.sampler = getattr(env, "sampler", None)
        self.layout = mdp.layout
        self.logger = logger
        self.profiler = profiler
        self.cuda_cache = cuda_cache
        self.distributed = distributed
        self.physics_health = physics_health
        self.world_size = distributed.world_size if distributed else 1
        self.wm = world_model
        self.policy = policy
        self.critic = critic
        self.unflatten = unflatten_state
        self.normalize_xi = normalize_xi
        for name, owner in (("env", env), ("buffer", buffer), ("mdp", mdp)):
            if bool(owner.recovery_enabled) != cfg.recovery_enabled:
                raise ValueError(f"{name}.recovery_enabled must match config.recovery_enabled")
        if bool(getattr(policy, "relative_orientation_dim", 0)) != cfg.actor_relative_orientation:
            raise ValueError("policy relative_orientation input must match config.actor_relative_orientation")
        optim = cfg.optim
        self._current_lr = optim.lr * optim.lr_scale
        if optimizers is None:
            optimizers = (
                torch.optim.Adam(world_model.parameters(), lr=self._current_lr, betas=optim.world_model_betas),
                torch.optim.Adam(policy.parameters(), lr=self._current_lr, betas=optim.actor_betas),
                torch.optim.Adam(critic.parameters(), lr=self._current_lr, betas=optim.critic_betas),
            )
        self.opt_wm, self.opt_policy, self.opt_critic = optimizers
        self.sim_steps = self.transitions = self.windows = 0
        self.global_sim_steps = self.global_transitions = self.global_windows = 0
        self.optimizer_steps = 0
        self._obs_history: torch.Tensor | None = None
        self._floor = torch.tensor(self.layout.wm_error_floor, dtype=torch.float32, device=self.device)
        per_frame = self.layout.goal_width(cfg.goal_mode)
        goal_dim = per_frame * cfg.goal_frames
        if (
            getattr(self.policy, "goal_norm", None) is not None
            and self.policy.goal_norm.mean.numel() != goal_dim
        ):
            raise ValueError(
                f"policy goal dimension {self.policy.goal_norm.mean.numel()} does not match {per_frame}*goal_frames={goal_dim}"
            )

    def state_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.state_dict(), "wm": self.wm.state_dict(),
            "critic": self.critic.state_dict(), "opt_policy": self.opt_policy.state_dict(),
            "opt_wm": self.opt_wm.state_dict(), "opt_critic": self.opt_critic.state_dict(),
            "sim_steps": self.sim_steps, "transitions": self.transitions, "windows": self.windows,
            "local_counts": {"sim_steps": self.sim_steps, "transitions": self.transitions, "windows": self.windows},
            "global_counts": {"sim_steps": self.global_sim_steps, "transitions": self.global_transitions,
                              "windows": self.global_windows},
            "optimizer_steps": self.optimizer_steps,
        }

    def _checkpoint_modules(self):
        return {"policy": self.policy, "wm": self.wm, "critic": self.critic}

    def validate_state_dict(self, snapshot: dict[str, Any], *, weights_only: bool = False) -> None:
        for name, module in self._checkpoint_modules().items():
            check_module(module, snapshot[name], name)
        if weights_only:
            return
        for name, optimizer in (("opt_policy", self.opt_policy), ("opt_wm", self.opt_wm),
                                ("opt_critic", self.opt_critic)):
            check_optimizer(optimizer, snapshot[name], name)
        for name in ("sim_steps", "transitions", "windows", "optimizer_steps"):
            counter(snapshot[name], name)
        for name in ("global_counts", "local_counts"):
            if name in snapshot:
                for key in ("sim_steps", "transitions", "windows"):
                    counter(snapshot[name][key], f"{name}.{key}")

    def load_state_dict(self, snapshot: dict[str, Any], *, weights_only: bool = False) -> None:
        """Restore learned tensors and update state; execution settings remain runtime-owned."""
        self.validate_state_dict(snapshot, weights_only=weights_only)
        for name, module in self._checkpoint_modules().items():
            module.load_state_dict(snapshot[name])
        if weights_only:
            return
        self.opt_policy.load_state_dict(snapshot["opt_policy"])
        self.opt_wm.load_state_dict(snapshot["opt_wm"])
        self.opt_critic.load_state_dict(snapshot["opt_critic"])
        self.cuda_cache.reset_clock()
        counts = snapshot.get("global_counts", snapshot)
        self.sim_steps, self.global_sim_steps = int(snapshot["sim_steps"]), int(counts["sim_steps"])
        self.transitions, self.global_transitions = int(snapshot["transitions"]), int(counts["transitions"])
        self.windows, self.global_windows = int(snapshot["windows"]), int(counts["windows"])
        self.optimizer_steps = int(snapshot["optimizer_steps"])

    def training_metrics(self, iteration: int, wm_only_iters: int) -> dict[str, float]:
        return {
            "Counts/transitions": float(self.transitions),
            "Counts/transitions_local": float(self.transitions),
            "Counts/transitions_global": float(self.global_transitions),
            "Counts/windows_local": float(self.windows),
            "Counts/windows_global": float(self.global_windows),
            "Counts/optimizersteps": float(self.optimizer_steps),
            "Counts/sim_steps_local": float(self.sim_steps),
            "Counts/sim_steps_global": float(self.global_sim_steps),
            "Training/world_size": float(self.world_size),
            "Training/envs_local": float(self.cfg.num_envs),
            "Training/envs_global": float(self.cfg.num_envs * self.world_size),
            "Training/wm_batch_local": float(self.cfg.wm_batch_size),
            "Training/wm_batch_global": float(self.cfg.wm_batch_size * self.world_size),
            "Training/wm_batches_per_iteration_local": float(self.cfg.wm_batches),
            "Training/wm_batches_per_iteration_global": float(
                self.cfg.wm_batches * self.world_size
            ),
            "Training/policy_batch_local": float(self.cfg.policy_batch_size),
            "Training/policy_batch_global": float(
                self.cfg.policy_batch_size * self.world_size
            ),
            "Training/lr_base": float(self.cfg.optim.lr),
            "Training/lr_scale": float(self.cfg.optim.lr_scale),
            "Training/lr_effective": float(self._current_lr),
            "Training/utd_per_vector_step": float(self.cfg.utd),
            "Training/wm_only_iters": float(wm_only_iters),
            "Training/policy_updates_enabled": float(
                iteration > wm_only_iters
            ),
            "Training/collection_action_limit": self.policy.action_limit,
            "Training/bound_bootstrap_value": float(self.cfg.bound_bootstrap_value),
            "Training/bootstrap_upper_bound": self.mdp.max_step_reward
            / (1.0 - self.cfg.gamma),
        }

    def _goal(
        self, reference: ReferenceBatch, state: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return reference.goal(self.cfg.goal_mode, rotation=state[1])

    def _as_state(self, value: Any) -> tuple[torch.Tensor, ...]:
        if isinstance(value, tuple) and len(value) == 6:
            return value
        return self.unflatten(value)

    @staticmethod
    def _norm_std(normalizer: Any) -> torch.Tensor:
        fn = getattr(normalizer, "std", None)
        return fn() if callable(fn) else normalizer.std

    @staticmethod
    def _mean_tensor(value: torch.Tensor) -> torch.Tensor:
        return value.detach().float().mean()

    def _update_running_norms(
        self,
        normalizers: tuple[Any, ...],
        samples: tuple[torch.Tensor, ...],
    ) -> None:
        if self.distributed is not None:
            self.distributed.update_running_norms(normalizers, samples)
            return
        for normalizer, sample in zip(normalizers, samples, strict=True):
            normalizer.update(sample)

    def _average_gradients(self, modules: nn.Module | tuple[nn.Module, ...]) -> None:
        if self.distributed is not None:
            self.distributed.average_gradients(_as_modules(modules))

    def _clip_gradient_norm(
        self, stage: str, modules: nn.Module | tuple[nn.Module, ...]
    ) -> torch.Tensor:
        """Clip all parameters belonging to this optimizer with a single norm."""
        parameters = [
            parameter
            for module in _as_modules(modules)
            for parameter in module.parameters()
        ]
        try:
            return nn.utils.clip_grad_norm_(parameters, self.cfg.optim.max_grad_norm, error_if_nonfinite=True)
        except RuntimeError as exc:
            raise FloatingPointError(f"{stage}: gradient norm is non-finite") from exc

    def _learning_rate(self, iteration: int) -> float:
        if iteration >= self.cfg.optim.lr_decay_iters:
            return self.cfg.optim.lr * self.cfg.optim.lr_scale * self.cfg.optim.lr_floor
        phase = 0.5 * (1.0 + math.cos(math.pi * iteration / self.cfg.optim.lr_decay_iters))
        return (
            self.cfg.optim.lr
            * self.cfg.optim.lr_scale
            * (self.cfg.optim.lr_floor + (1.0 - self.cfg.optim.lr_floor) * phase)
        )

    def set_lr(self, iteration: int) -> float:
        lr = self._learning_rate(iteration)
        self._current_lr = lr
        for optimizer in (self.opt_wm, self.opt_policy, self.opt_critic):
            for group in optimizer.param_groups:
                group["lr"] = lr
        return lr

    def _obs(
        self, state: tuple[torch.Tensor, ...], action: torch.Tensor, xi: torch.Tensor
    ):
        return self.mdp.obs(state, action, xi)

    def _relative_orientation(
        self, state, reference: ReferenceBatch, *, noise=False, generator=None
    ):
        value = relative_root_orientation(state[1], reference.now.R)
        if noise:
            draw = (
                torch.rand_like(value)
                if generator is None
                else torch.rand(
                    value.shape,
                    device=value.device,
                    dtype=value.dtype,
                    generator=generator,
                )
            )
            value = value + (2.0 * draw - 1.0) * self.mdp.noise_cfg.relative_orientation
        return value

    def _check_physics(self) -> None:
        if self.physics_health is not None:
            self.physics_health.check()

    def collect(self, steps: int, *, iteration: int) -> None:
        self._check_physics()
        if steps:
            self.cuda_cache.before_collection(iteration)
        with self.profiler.record("collection"):
            for _ in range(steps):
                self.collect_step()

    def _prepare_reference(self, state):
        return nullcontext(None)

    def _reference_metrics(self, plan_ids, reference):
        pass

    def _adjust_orientation(self, observation, state, reference, decision):
        return observation

    def _record_transition(self, action, plan_ids, decision):
        executed = self.env.step(action)
        self._check_physics()
        self.buffer.add(executed)
        return executed

    def _collection_input(self):
        return None, None

    def _endpoint_features(self, state0, state1, executed, context):
        return None, self.wm.targets(state0, state1, None, None)

    def collect_step(self) -> None:
        observation = self.env.observe()
        state = self._as_state(observation.state)
        policy_obs = self._update_collection_history(observation, state)
        with self._prepare_reference(state) as decision:
            executed, reference, context = self._execute_control_step(state, observation, policy_obs, decision)
        with torch.no_grad():
            state0 = self._as_state(executed["s"])
            state1 = self._as_state(executed["s1"])
            latent, target = self._endpoint_features(state0, state1, executed, context)
            self._update_running_norms(
                (self.wm.in_norm, self.wm.out_norm),
                (
                    self.wm.inputs(
                        state0,
                        executed["a"],
                        executed["a_prev"],
                        self.normalize_xi(executed["xi"]),
                        latent,
                    ),
                    target,
                ),
            )
        self.sim_steps += self.cfg.num_envs
        self.transitions += self.cfg.num_envs
        self.global_sim_steps += self.cfg.num_envs * self.world_size
        self.global_transitions += self.cfg.num_envs * self.world_size
        self._collection_metrics(executed, state0, reference)

    def _update_collection_history(self, observation, state):
        policy_obs = observation.policy_observation
        if policy_obs is None:
            policy_obs = self.mdp.add_noise(self._obs(state, observation.previous_action, observation.xi))
        fresh = observation.episode_step == 0
        if self._obs_history is None:
            self._obs_history = (
                policy_obs.unsqueeze(1).expand(-1, self.cfg.hist, -1).clone()
            )
        else:
            shifted = torch.cat(
                (self._obs_history[:, 1:], policy_obs.unsqueeze(1)), 1
            )
            self._obs_history = torch.where(
                fresh[:, None, None], policy_obs.unsqueeze(1), shifted
            )
        return policy_obs

    def _execute_control_step(self, state, observation, policy_obs, decision):
        plan_ids, phases = self.env.reference_address()
        reference = self.reference.sample(
            plan_ids, phases, self.cfg.goal_frames
        )
        goal = self._goal(reference, state)
        self._reference_metrics(plan_ids, reference)
        with torch.no_grad():
            self._update_running_norms(
                (self.policy.obs_norm, self.policy.goal_norm),
                (policy_obs, goal),
            )
            policy_input, context = self._collection_input()
            if self.cfg.actor_relative_orientation:
                orientation = observation.relative_orientation
                if orientation is not None:
                    orientation = self._adjust_orientation(orientation, state, reference, decision)
                else:
                    orientation = self._relative_orientation(
                        state, reference, noise=True
                    )
                action = self.policy(
                    self._obs_history, goal, policy_input, orientation
                )
            else:
                action = self.policy(self._obs_history, goal, policy_input)
            noisy_action = action + self.cfg.action_noise_std * torch.randn_like(
                action
            )
            # Noise precedes the shared execution bound; Policy.forward stays raw.
            action = clip_action(noisy_action, self.policy.action_limit)
            self.logger.accumulate(
                {
                    "Collection/action_clip_fraction": (
                        noisy_action.abs() > self.policy.action_limit
                    )
                    .float()
                    .mean(),
                    "Collection/raw_action_abs_max_mean": noisy_action.abs().amax(),
                }
            )
            executed = self._record_transition(action, plan_ids, decision)
        return executed, reference, context

    def _collection_metrics(self, executed, state0, reference):
        self.logger.accumulate(
            {
                "Train/reward": self._mean_tensor(executed["r"]) / self.mdp.max_step_reward,
                "Tracking/survival": (
                    1.0 - executed.get("done", executed["term"]).float()
                ).mean(),
                "Train/termination": executed["term"].float().mean(),
                "Tracking/root_height_error_m": (
                    reference.now.p[:, 2] - state0[0][:, 2]
                )
                .abs()
                .mean(),
                "Tracking/gravity_z_error": (
                    reference.now.R[:, 2, 2] - state0[1][:, 2, 2]
                )
                .abs()
                .mean(),
            }
        )
        if "ep_len" in executed:
            self.logger.accumulate(
                {"Train/episode_length": executed["ep_len"]},
                sample_counts={
                    "Train/episode_length": executed["ep_len"].numel()
                },
            )
        if "ep_ret_norm" in executed:
            self.logger.accumulate(
                {
                    "Train/reward_fraction_actual_length": executed[
                        "ep_ret_norm"
                    ]
                },
                sample_counts={
                    "Train/reward_fraction_actual_length": executed[
                        "ep_ret_norm"
                    ].numel()
                },
            )
        if "terms" in executed:
            for name, value in executed["terms"].items():
                self.logger.accumulate({f"Reward/{name}": value})
            for name in (
                "e_body_pos",
                "e_body_ori",
                "e_root_pos",
                "action_rate",
                "joint_limit",
            ):
                if name in executed["terms"]:
                    self.logger.accumulate(
                        {f"Tracking/{name}": executed["terms"][name]}
                    )

    def _initial_observation_history(self, history):
        """Reconstruct the actor's sensor history from sampled replay states."""
        with torch.no_grad():
            observation = self._obs(
                self._as_state(history["s"]), history["a_prev"], history["xi"]
            )
        noisy = self.mdp.add_noise(observation)
        # Replay clamps missing predecessors to the oldest retained frame.
        # Reuse that frame's noisy observation, including when it is the seed,
        # just as collection repeats one already-noisy observation on reset.
        # Keep the original draw shape/RNG budget; real history slots retain
        # their exact draws. Episode steps also handle an overwritten ring edge.
        episode_steps = history["ep_step"].long()
        source = noisy.shape[1] - 1 - (episode_steps[:, -1:] - episode_steps)
        return noisy.gather(1, source[..., None].expand_as(noisy))

    def _critic_input(
        self,
        state: tuple[torch.Tensor, ...],
        reference: ReferenceBatch,
        xi_n: torch.Tensor,
        goal: torch.Tensor,
        latent: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        remaining: torch.Tensor | None = None,
        body_state: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        context = (
            {"remaining": remaining, "body_state": body_state}
            if self.cfg.recovery_enabled
            else {}
        )
        parts = [self.mdp.critic_features(state, reference, xi_n, **context), goal]
        parts.extend(self._critic_conditioning(state, latent))
        result = torch.cat(parts, -1)
        expected = getattr(self.critic, "in_dim", result.shape[-1])
        if result.shape[-1] != expected:
            raise ValueError(
                f"critic input width {result.shape[-1]} does not match Critic({expected}); "
            )
        return result

    def _critic_conditioning(self, state, context):
        return ()

    def _wm_modules(self):
        return (self.wm,)

    def _imagination_model(self):
        return self.wm.step, {}

    def _imagination_context(self, seed):
        return None

    def _actor_context(self, context):
        return None

    def _critic_context(self, context, *, history=False):
        return None

    def _advance_imagination(self, model_step, state, action, previous, xi, context, step, reference):
        return model_step(state, action, previous, xi)

    def _critic_normalization_features(self, features):
        return features

    @staticmethod
    def _set_requires_grad(module: nn.Module, value: bool) -> None:
        for parameter in module.parameters():
            parameter.requires_grad_(value)

    def _bootstrap_value(self, value: torch.Tensor) -> torch.Tensor:
        """Optional A/B bound on targets; raw predictions still train under MSE."""
        if not self.cfg.bound_bootstrap_value:
            return value
        upper = self.mdp.max_step_reward / (1.0 - self.cfg.gamma)
        # A finite reward bound must not hide NaN/Inf in a failed critic.
        return torch.where(torch.isfinite(value), value.clamp_max(upper), value)

    def update_actor_critic(self) -> dict[str, torch.Tensor]:
        """Optimize the policy through imagined dynamics, then fit its value function."""
        self._check_physics()
        with self.profiler.record("actor"):
            seed, history = self.buffer.sample_starts(
                self.cfg.policy_batch_size,
                self.cfg.hist,
                self.cfg.horizon,
                self.motion,
                **(
                    {"bin_probabilities": self.sampler.actor_probabilities}
                    if self.sampler is not None
                    else {}
                ),
            )
            start = self._prepare_imagination(seed, history)
            with self._frozen_predictors():
                trajectory = self._rollout_imagination(start)
                outcome = self._compute_imagined_returns(start, trajectory)
                metrics = self._optimize_actor(start, trajectory, outcome)
        with self.profiler.record("critic"):
            batch = self._critic_training_batch(start, trajectory, outcome)
            metrics.update(self._fit_critic_epochs(*batch))
        return metrics

    def _prepare_imagination(self, seed, history):
        state0 = self._as_state(seed["s"])
        xi = seed["xi"]
        xi_n = self.normalize_xi(xi)
        plan_ids, phases0 = seed["ref_id"], seed["ref_phase"]
        reference0 = self.reference.sample(plan_ids, phases0, self.cfg.goal_frames)
        goal0 = self._goal(reference0, state0)
        obs_history = self._initial_observation_history(history)
        return ImaginationStart(seed, state0, xi_n, plan_ids, phases0, reference0, goal0, obs_history)

    @contextmanager
    def _frozen_predictors(self):
        frozen_modules = (*self._wm_modules(), self.critic)
        frozen_state = [
            (
                module.training,
                [parameter.requires_grad for parameter in module.parameters()],
            )
            for module in frozen_modules
        ]
        for module in frozen_modules:
            module.eval()
            self._set_requires_grad(module, False)
        try:
            yield
        finally:
            for module, (training, gradients) in zip(
                frozen_modules, frozen_state, strict=True
            ):
                module.train(training)
                for parameter, requires_grad in zip(
                    module.parameters(), gradients, strict=True
                ):
                    parameter.requires_grad_(requires_grad)

    def _rollout_imagination(self, start):
        seed, state0, xi_n = start.seed, start.state, start.normalized_xi
        plan_ids, phases0, reference0 = start.plan_ids, start.phases, start.reference
        xi, obs_history, goal = seed["xi"], start.history, start.goal
        reference = reference0
        action_prev = seed["a_prev"]
        state = state0
        states = []
        actions = []
        action_clip_counts = []
        action_maxima = []
        previous_actions = []
        goals = []
        policy_forward = self.policy
        model_step, checkpoint_context = self._imagination_model()
        # These calls are deterministic and only read normalization state.
        # Noise, camera queues and geometry remain outside recomputation.
        if self.cfg.actor_recompute != "none":
            policy_forward = partial(
                checkpoint,
                policy_forward,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        if self.cfg.actor_recompute == "full":
            model_step = partial(
                checkpoint,
                model_step,
                use_reentrant=False,
                preserve_rng_state=False,
                **checkpoint_context,
            )
        context = self._imagination_context(seed)
        for step in range(self.cfg.horizon):
            next_reference = self.reference.sample(
                plan_ids, phases0 + step + 1, self.cfg.goal_frames
            )
            previous_actions.append(action_prev)
            if self.cfg.actor_relative_orientation:
                # Use this pre-action predicted state/frame. Pass the tensor
                # explicitly so recomputation cannot read a later reference.
                orientation = self._relative_orientation(
                    state, reference, noise=True
                )
                raw_action = policy_forward(
                    obs_history, goal, self._actor_context(context), orientation
                )
            else:
                raw_action = policy_forward(obs_history, goal, self._actor_context(context))
            action = clip_action(raw_action, self.policy.action_limit)
            raw_magnitude = raw_action.detach().abs()
            action_clip_counts.append(
                (raw_magnitude > self.policy.action_limit).sum()
            )
            action_maxima.append(raw_magnitude.amax())
            state = self._advance_imagination(model_step, state, action, action_prev, xi_n, context, step, next_reference)
            reference = next_reference
            obs = self.mdp.add_noise(self._obs(state, action, xi))
            obs_history = torch.cat((obs_history[:, 1:], obs.unsqueeze(1)), 1)
            goal = self._goal(reference, state)
            states.append(state)
            actions.append(action)
            goals.append(goal)
            action_prev = action
        return ImaginedTrajectory(states, actions, previous_actions, goals, context, action_clip_counts, action_maxima)

    def _compute_imagined_returns(self, start, trajectory):
        seed, xi_n = start.seed, start.normalized_xi
        plan_ids, phases0, reference0 = start.plan_ids, start.phases, start.reference
        states, actions, previous_actions = trajectory.states, trajectory.actions, trajectory.previous_actions
        state, goal, context = states[-1], trajectory.goals[-1], trajectory.context
        bodies = None
        batch = self.cfg.policy_batch_size
        horizon = self.cfg.horizon
        flat = lambda values: torch.stack(values).flatten(0, 1)  # noqa: E731
        states_flat = tuple(
            flat([item[i] for item in states]) for i in range(6)
        )
        future_phases = (
            phases0[None]
            + torch.arange(1, horizon + 1, device=self.device)[:, None]
        )
        rollout_ids = plan_ids[None].expand_as(future_phases)
        rollout_reference = self.reference.sample(
            rollout_ids.flatten(), future_phases.flatten(), bodies=True
        )
        actions_flat = flat(actions)
        previous_flat = flat(previous_actions)
        body_context, clock_context, tail_context = {}, {}, {}
        if self.cfg.recovery_enabled:
            # Share the post-state FK across reward, hazard and both
            # critic paths. The WM never predicts an episode clock.
            bodies = self.mdp.kin.forward(*states_flat)
            body_context = {"body_state": bodies}
            ages = (
                seed["ep_step"][None]
                + torch.arange(horizon, device=self.device)[:, None]
            )
            roles = seed["recovery_role"][None].expand_as(ages)
            clock_context = {
                "recovery_role": roles.flatten(),
                "ep_step": ages.flatten(),
            }
            tail_remaining = remaining_protection(
                seed["recovery_role"], seed["ep_step"] + horizon,
                recovery_cfg=self.mdp.mdp_cfg.recovery, timing=self.mdp.timing,
            )
            tail_context = {
                "remaining": tail_remaining,
                "body_state": tuple(
                    value.reshape(horizon, batch, *value.shape[1:])[-1]
                    for value in bodies
                ),
            }
        rewards = self.mdp.reward(
            states_flat,
            rollout_reference,
            actions_flat,
            previous_flat,
            **body_context,
        ).view(horizon, batch)
        termination = self.mdp.soft_termination(
            states_flat, rollout_reference, **body_context, **clock_context
        ).view(horizon, batch)
        source_reference = self.reference.sample(rollout_ids, future_phases - 1)
        valid_reference = reference0.valid[None] & source_reference.valid
        clip_finished = rollout_reference.expiry.episode_end.view(
            horizon, batch
        )
        rewards = torch.where(valid_reference, rewards, 0.0)
        termination = torch.where(clip_finished, 1.0, termination)
        alive = torch.cumprod(1.0 - termination, 0)
        survival_at_step = torch.cat(
            (torch.ones(1, batch, device=self.device), alive[:-1]), 0
        )
        discount = self.cfg.gamma ** torch.arange(
            horizon, device=self.device, dtype=torch.float32
        ).unsqueeze(-1)
        imagined_return = (discount * survival_at_step * rewards).sum(0)
        survival = alive[-1]
        tail_reference = self.reference.sample(
            plan_ids, phases0 + horizon, bodies=True
        )
        final_critic = self.critic(
            self._critic_input(
                state,
                tail_reference,
                xi_n,
                goal,
                self._critic_context(context),
                **tail_context,
            )
        )
        reward_return = imagined_return
        bootstrap_return = (
            (self.cfg.gamma**horizon)
            * survival
            * self._bootstrap_value(final_critic)
        )
        imagined_return = reward_return + bootstrap_return
        return ImaginedReturns(rewards, termination, valid_reference, bodies, survival_at_step,
                               survival, final_critic, reward_return, bootstrap_return, imagined_return)

    def _optimize_actor(self, start, trajectory, outcome):
        seed, actions = start.seed, trajectory.actions
        action_clip_counts, action_maxima = trajectory.clip_counts, trajectory.action_maxima
        horizon, batch = self.cfg.horizon, self.cfg.policy_batch_size
        rewards, survival, survival_at_step = outcome.rewards, outcome.survival, outcome.survival_at_step
        final_critic, imagined_return = outcome.tail_value, outcome.total
        reward_return, bootstrap_return = outcome.discounted_reward, outcome.bootstrap
        replay_weight = (
            seed["sampling_weight"] if self.sampler is not None else 1.0
        )
        actor_loss = -(imagined_return * replay_weight).mean()
        self.opt_policy.zero_grad(set_to_none=True)
        actor_loss.backward()
        self._average_gradients(self.policy)
        actor_grad = self._clip_gradient_norm("actor update", self.policy)
        nn.utils.clip_grad_value_(self.policy.parameters(), self.cfg.optim.actor_grad_value_clip)
        self.opt_policy.step()
        self.optimizer_steps += 1

        reward_sum = (survival_at_step * rewards).detach().sum(0)
        tail_over_bound = (
            (
                (
                    final_critic.detach()
                    > self.mdp.max_step_reward / (1.0 - self.cfg.gamma)
                )
                & torch.isfinite(final_critic.detach())
            )
            .float()
            .mean()
        )
        actor_metrics = {
            "Loss/actor": actor_loss.detach(),
            "Gradient/actor": actor_grad.detach(),
            "Tracking/imagined_return": (reward_sum / horizon / self.mdp.max_step_reward)
            .mean()
            .detach(),
            "Tracking/imagined_survival": survival.mean().detach(),
            "Actor/reward_return": (reward_return * replay_weight)
            .mean()
            .detach(),
            "Actor/bootstrap_return": (bootstrap_return * replay_weight)
            .mean()
            .detach(),
            "Critic/raw_tail_value_max_mean": final_critic.detach().amax(),
            "Critic/raw_tail_over_bound_fraction": tail_over_bound,
            "Critic/bootstrap_bound_fraction": (
                tail_over_bound
                if self.cfg.bound_bootstrap_value
                else final_critic.new_zeros(())
            ),
            "Imagination/action_clip_fraction": (
                torch.stack(action_clip_counts).sum()
                / (horizon * batch * actions[0].shape[-1])
            ),
            "Imagination/raw_action_abs_max_mean": torch.stack(
                action_maxima
            ).amax(),
        }
        return actor_metrics

    @torch.no_grad()
    def _critic_training_batch(self, start, trajectory, outcome):
        seed, state0, xi_n = start.seed, start.state, start.normalized_xi
        phases0, plan_ids, goal0, reference0 = start.phases, start.plan_ids, start.goal, start.reference
        context, states, goals = trajectory.context, trajectory.states, trajectory.goals
        horizon, batch = self.cfg.horizon, self.cfg.policy_batch_size
        valid_reference, bodies = outcome.valid, outcome.bodies
        rewards, termination = outcome.rewards, outcome.termination
        replay_weight = seed["sampling_weight"] if self.sampler is not None else 1.0
        states_with_seed = tuple(
            torch.cat(
                (
                    state0[i].unsqueeze(0),
                    torch.stack([item[i].detach() for item in states]),
                ),
                0,
            )
            for i in range(6)
        )
        phases_with_seed = (
            phases0[None]
            + torch.arange(horizon + 1, device=self.device)[:, None]
        )
        ids_with_seed = plan_ids[None].expand_as(phases_with_seed)
        critic_reference = self.reference.sample(
            ids_with_seed.flatten(), phases_with_seed.flatten(), bodies=True
        )
        goals_with_seed = torch.cat((goal0.unsqueeze(0), torch.stack(goals)), 0)
        xi_with_seed = xi_n.unsqueeze(0).expand(self.cfg.horizon + 1, -1, -1)
        flat_states = tuple(value.flatten(0, 1) for value in states_with_seed)
        critic_condition = self._critic_context(context, history=True)
        critic_context = {}
        if self.cfg.recovery_enabled:
            state_ages = (
                seed["ep_step"][None]
                + torch.arange(horizon + 1, device=self.device)[:, None]
            )
            remaining = remaining_protection(
                seed["recovery_role"][None], state_ages,
                recovery_cfg=self.mdp.mdp_cfg.recovery, timing=self.mdp.timing,
            )
            seed_bodies = self.mdp.kin.forward(*state0)
            critic_bodies = tuple(
                torch.cat(
                    (
                        start[None],
                        future.detach().reshape(
                            horizon, batch, *future.shape[1:]
                        ),
                    ),
                    0,
                ).flatten(0, 1)
                for start, future in zip(seed_bodies, bodies, strict=True)
            )
            critic_context = {
                "remaining": remaining.flatten(),
                "body_state": critic_bodies,
            }
        critic_x = self._critic_input(
            flat_states,
            critic_reference,
            xi_with_seed.flatten(0, 1),
            goals_with_seed.flatten(0, 1),
            critic_condition,
            **critic_context,
        )
        critic_x = critic_x.view(
            self.cfg.horizon + 1, self.cfg.policy_batch_size, -1
        )
        norm_input = self._critic_normalization_features(critic_x.flatten(0, 1))
        valid_states = torch.cat((reference0.valid[None], valid_reference), 0)
        self._update_running_norms(
            (self.critic.norm,), (norm_input[valid_states.flatten()],)
        )
        values = self._bootstrap_value(self.critic(critic_x))
        returns = values[-1]
        targets_descending = []
        for step in range(self.cfg.horizon - 1, -1, -1):
            returns = rewards[step].detach() + self.cfg.gamma * (
                1.0 - termination[step].detach()
            ) * (
                (1.0 - self.cfg.gae_lambda) * values[step + 1]
                + self.cfg.gae_lambda * returns
            )
            targets_descending.append(returns)
        targets = torch.stack(targets_descending[::-1])
        critic_inputs = critic_x[:-1].reshape(-1, critic_x.shape[-1])
        target_values = targets.reshape(-1)
        valid_critic = valid_reference.reshape(-1)
        critic_weight = (
            torch.ones_like(valid_reference, dtype=targets.dtype)
            * replay_weight
        ).reshape(-1)
        return critic_inputs, target_values, valid_critic, critic_weight

    def _fit_critic_epochs(self, critic_inputs, target_values, valid_critic, critic_weight):
        count = critic_inputs.shape[0]
        minibatch = max(1, count // self.cfg.critic_minibatches)
        critic_loss = torch.zeros((), device=self.device)
        for _ in range(self.cfg.critic_epochs):
            permutation = torch.randperm(count, device=self.device)
            for index in range(self.cfg.critic_minibatches):
                selected = permutation[index * minibatch : (index + 1) * minibatch]
                if selected.numel() == 0:
                    continue
                prediction = self.critic(critic_inputs[selected])
                # Paper Eq. (3): time SUM / batch MEAN. The reference code
                # instead takes a time-and-batch mean (a factor H smaller).
                squared_error = (prediction - target_values[selected]).square()
                critic_loss = (
                    self.cfg.horizon
                    * torch.where(
                        valid_critic[selected],
                        squared_error * critic_weight[selected],
                        0.0,
                    ).mean()
                )
                self.opt_critic.zero_grad(set_to_none=True)
                critic_loss.backward()
                self._average_gradients(self.critic)
                critic_grad = self._clip_gradient_norm("critic update", self.critic)
                self.opt_critic.step()
                self.optimizer_steps += 1
        return {"Loss/critic": critic_loss.detach(), "Gradient/critic": critic_grad.detach()}

    def _initial_world_context(self, sample):
        return None

    def _predict_world_step(self, state, sample, step, context):
        return self.wm.step(state, sample["a"][:, step], sample["a_prev"][:, step],
                            self.normalize_xi(sample["xi"][:, step])), None

    def _world_context_error(self, sample, step, context, std, mask, losses, errors):
        pass

    def _finish_world_context(self, sample, window, context, losses):
        return {}

    def _world_model_rollout(self, sample, window):
        state = self._as_state(sample["s"][:, 0])
        context = self._initial_world_context(sample)
        losses, normalized_errors, physical_errors, latent_errors = [], [], [], []
        std = torch.maximum(self._norm_std(self.wm.out_norm), self._floor)
        for step in range(window):
            mask = sample["mask"][:, step]
            state, context = self._predict_world_step(state, sample, step, context)
            error = self.wm.state_error(state, self._as_state(sample["s1"][:, step]))
            self._world_context_error(sample, step, context, std, mask, losses, latent_errors)
            normalized = (error[..., :self.layout.state_dim] / std[..., :self.layout.state_dim]) ** 2
            # Local raw-state SSE choice. Eq. (1) leaves state scaling unspecified;
            # the reference implementation instead uses inverse-variance weights.
            losses.append((error[..., :self.layout.state_dim].square().sum(-1) * mask).sum())
            normalized_errors.append((normalized.mean(-1) * mask).sum())
            physical_errors.append((error[..., :self.layout.state_dim].square().mean(-1) * mask).sum())
        scan_metrics = self._finish_world_context(sample, window, context, losses)
        return {
            "state": state,
            "latent": context,
            "losses": losses,
            "normalized_errors": normalized_errors,
            "physical_errors": physical_errors,
            "latent_errors": latent_errors,
            "scan_metrics": scan_metrics,
        }

    def _before_world_backward(self, rollout, batch):
        return None

    def _after_world_backward(self, context):
        return {}

    def _world_metrics(self, rollout, sample, gradient_metrics):
        return gradient_metrics

    def update_world_model(self) -> dict[str, torch.Tensor]:
        """Run one of the ten independently sampled world-model Adam updates."""
        self._check_physics()
        with self.profiler.record("model"):
            sample = self.buffer.sample_windows(
                self.cfg.wm_batch_size,
                self.cfg.wm_window,
                **(
                    {
                        "motion": self.motion,
                        "bin_probabilities": self.sampler.wm_probabilities,
                    }
                    if self.sampler is not None
                    else {}
                ),
            )
            if self.sampler is not None:
                # Replay caps the actual rank-local proposal. Importance
                # weights retain the global bin objective under DDP averaging.
                sample = {
                    **sample,
                    "mask": sample["mask"] * sample["sampling_weight"][:, None],
                }
            rollout = self._world_model_rollout(sample, self.cfg.wm_window)
            losses = rollout["losses"]
            normalized_errors = rollout["normalized_errors"]
            physical_errors = rollout["physical_errors"]
            batch = self.cfg.wm_batch_size
            first_mask = sample["mask"][:, 0]
            last_mask = sample["mask"][:, -1]
            # Eq. 1 is feature-SUM across the window, MEAN over sampled windows.
            # The replay window length is not part of the loss denominator.
            loss = torch.stack(losses).sum() / batch
            predicted = self._wm_modules()
            self.opt_wm.zero_grad(set_to_none=True)
            gradient_context = self._before_world_backward(rollout, batch)
            loss.backward()
            self._average_gradients(predicted)
            cap_metrics = self._after_world_backward(gradient_context)
            grad_norm = self._clip_gradient_norm("world model update", predicted)
            self.opt_wm.step()
            self.optimizer_steps += 1
            self.windows += batch
            self.global_windows += batch * self.world_size
            rmse_1 = torch.sqrt(physical_errors[0] / first_mask.sum().clamp_min(1))
            rmse_last = torch.sqrt(physical_errors[-1] / last_mask.sum().clamp_min(1))
            normalized_1 = torch.sqrt(
                normalized_errors[0] / first_mask.sum().clamp_min(1)
            )
            normalized_last = torch.sqrt(
                normalized_errors[-1] / last_mask.sum().clamp_min(1)
            )
            return {
                "Model/loss": loss.detach(),
                "Model/physical_rmse_1": rmse_1.detach(),
                f"Model/physical_rmse_{self.cfg.wm_window}": rmse_last.detach(),
                "Model/running_std_normalized_rmse_1": normalized_1.detach(),
                f"Model/running_std_normalized_rmse_{self.cfg.wm_window}": normalized_last.detach(),
                "Gradient/world_model": grad_norm.detach(),
                "Model/mean_running_std_normalized_window_error": (
                    torch.stack(normalized_errors).sum()
                    / sample["mask"].sum().clamp_min(1)
                ).detach(),
                "Model/mean_physical_mse": (
                    torch.stack(physical_errors).sum()
                    / sample["mask"].sum().clamp_min(1)
                ).detach(),
                **self._world_metrics(rollout, sample, cap_metrics),
            }

    def world_model_diagnostics(
        self, horizons: tuple[int, ...] = (1, 8, 32)
    ) -> dict[str, torch.Tensor]:
        available = int(self.buffer.size)
        wanted = min(max(horizons), available)
        if wanted < min(horizons):
            return {}
        sample = self.buffer.sample_windows(self.cfg.wm_batch_size, wanted)
        return self._diagnose_sample(sample, wanted, horizons)

    def _diagnose_sample(self, sample, wanted, horizons):
        metrics = {}
        std = torch.maximum(self._norm_std(self.wm.out_norm), self._floor)
        with torch.no_grad():
            state = self._as_state(sample["s"][:, 0])
            context = self._initial_world_context(sample)
            for step in range(wanted):
                state, context = self._predict_world_step(state, sample, step, context)
                target = self._as_state(sample["s1"][:, step])
                error = self.wm.state_error(state, target)
                normalized = (error[..., :self.layout.state_dim] / std[..., :self.layout.state_dim]).square()
                mask = sample["mask"][:, step]
                denominator = mask.sum().clamp_min(1)
                for horizon in horizons:
                    if step + 1 == horizon:
                        metrics[f"Model/physical_rmse_{horizon}"] = torch.sqrt(
                            (error[..., :self.layout.state_dim].square().mean(-1) * mask).sum()
                            / denominator
                        )
                        metrics[f"Model/running_std_normalized_rmse_{horizon}"] = (
                            torch.sqrt((normalized.mean(-1) * mask).sum() / denominator)
                        )
                if step + 1 in horizons:
                    groups = {
                        "root_pos": slice(0, 3),
                        "root_rot": slice(3, 9),
                        "root_linvel": slice(9, 12),
                        "root_angvel": slice(12, 15),
                        "joint_pos": self.layout.joint_pos,
                        "joint_vel": self.layout.joint_vel,
                    }
                    for name, group in groups.items():
                        metrics[f"Model/physical_{name}_rmse_{step + 1}"] = torch.sqrt(
                            (error[..., group].square().mean(-1) * mask).sum()
                            / denominator
                        )
                        metrics[
                            f"Model/running_std_normalized_{name}_rmse_{step + 1}"
                        ] = torch.sqrt(
                            (normalized[..., group].mean(-1) * mask).sum() / denominator
                        )
        return metrics
