"""Model-based tracking algorithm and its optimizer state."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import copy
import os
from typing import Any

import torch
from torch import nn

from supermimic.data.reference import ReferenceBatch, ReferenceState
from supermimic.learning.algorithms import diagnostics, returns
from supermimic.learning.algorithms import rollout as rollout_math
from supermimic.learning.algorithms.returns import ImaginationStart, ImaginedTrajectory
from supermimic.learning.config import SuperMimicAlgCfg
from supermimic.learning.env.vec_env import ModelBasedVecEnv
from supermimic.learning.utils.restore import check_module, check_optimizer, counter
from supermimic.tasks.tracking.mdp import clip_action, flatten_state, relative_root_orientation


def _as_modules(modules: nn.Module | tuple[nn.Module, ...]) -> tuple[nn.Module, ...]:
    return modules if isinstance(modules, tuple) else (modules,)


class SuperMimicAlgorithm:
    """Own replay, model parameters, optimizer state and rollout histories."""

    diagnostic_observer = None

    def __init__(
        self,
        env: ModelBasedVecEnv,
        buffer,
        mdp,
        world_model,
        policy,
        critic,
        unflatten_state,
        normalize_xi,
        cfg: SuperMimicAlgCfg,
        *,
        device,
        logger,
        profiler,
        cuda_cache,
        distributed=None,
        physics_health=None,
        optimizers=None,
    ):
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
        optim = cfg.optim
        self._current_lr = optim.lr * optim.lr_scale
        graph_env = os.environ.get("SUPERMIMIC_CUDA_GRAPH", "").strip().lower()
        self._use_cuda_graph = (
            self.device.type == "cuda"
            and (cfg.cuda_graph or graph_env in ("1", "true", "yes"))
            and distributed is None
        )
        self._pi_lr_decay_start: int | None = None
        if optimizers is None:
            use_fused = self.device.type == "cuda"
            cap = self._use_cuda_graph
            def _adam_kw(lr_val, betas):
                if cap:
                    return {"lr": torch.tensor(float(lr_val), device=self.device), "betas": betas, "fused": True, "capturable": True}
                return {"lr": lr_val, "betas": betas, **({"fused": True} if use_fused else {})}
            pi_lr0 = self._current_lr * optim.pi_lr_mult
            opt_wm = (
                rollout_math.MuonAdam(world_model, [world_model.net], lr=self._current_lr, betas=optim.world_model_betas, fused=use_fused, capturable=cap)
                if optim.world_model_opt == "muon"
                else torch.optim.Adam(world_model.parameters(), **_adam_kw(self._current_lr, optim.world_model_betas))
            )
            opt_policy = (
                rollout_math.MuonAdam(policy, [policy.encoder, policy.decoder], lr=pi_lr0, betas=optim.actor_betas, fused=use_fused, capturable=cap)
                if optim.actor_opt == "muon"
                else torch.optim.Adam(policy.parameters(), **_adam_kw(pi_lr0, optim.actor_betas))
            )
            opt_critic = torch.optim.Adam(critic.parameters(), **_adam_kw(self._current_lr, optim.critic_betas))
            optimizers = (opt_wm, opt_policy, opt_critic)
        self.opt_wm, self.opt_policy, self.opt_critic = optimizers
        self.sim_steps = self.transitions = self.windows = 0
        self.global_sim_steps = self.global_transitions = self.global_windows = 0
        self.optimizer_steps = 0
        self._obs_history: torch.Tensor | None = None
        floor_values = self.layout.wm_error_floor
        if getattr(self.wm, "rotation_mode", "6d") == "so3":
            floor_values = floor_values[:3] + floor_values[3:6] + floor_values[9:]
        self._floor = torch.tensor(floor_values, dtype=torch.float32, device=self.device)
        self._wm_phys_dim = int(getattr(self.wm, "physical_out_dim", self.layout.state_dim))
        self.policy_ema = None
        self._policy_ema_steps = 0
        if cfg.policy_ema > 0.0:
            self.policy_ema = copy.deepcopy(self.policy).eval()
            for parameter in self.policy_ema.parameters():
                parameter.requires_grad_(False)
        self._mirror = (
            rollout_math.StateMirror(self.mdp.kin.joint_names, self.layout, self.device)
            if cfg.wm_mirror > 0.0
            else None
        )
        rollout_math.validate_goal_width(policy, self.layout.goal_width(cfg.goal_mode), cfg.goal_frames)
        if self.device.type == "cuda":
            tf32_env = os.environ.get("SUPERMIMIC_TF32", "1").strip().lower()
            if tf32_env not in ("0", "false", "no"):
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            amp_env = os.environ.get("SUPERMIMIC_AMP", "auto").strip().lower()
            amp_dtype = (
                torch.bfloat16
                if amp_env in ("bf16", "bfloat16") or (amp_env == "auto" and cfg.num_envs >= 256)
                else None
            )
            if amp_dtype is not None:
                for module in (self.wm, self.policy, self.critic):
                    for submodule in module.modules():
                        if hasattr(submodule, "amp_dtype"):
                            submodule.amp_dtype = amp_dtype
        self._wm_step_fn = self.wm.step
        self._wm_state_error_fn = self.wm.state_error
        self._policy_forward_fn = self.policy.forward
        self._policy_encode_fn = getattr(self.policy, "encode", None)
        self._critic_forward_fn = self.critic.forward
        self._critic_step_loss_fn = self._critic_step_loss
        self._critic_targets_fn = returns.critic_targets
        recompute_env = os.environ.get("SUPERMIMIC_ACTOR_RECOMPUTE", "").strip().lower()
        self._actor_recompute = recompute_env if recompute_env in ("none", "policy", "full") else cfg.actor_recompute
        grad_check_env = os.environ.get("SUPERMIMIC_GRAD_CHECK", "").strip().lower()
        self._grad_check = grad_check_env if grad_check_env in ("strict", "device", "off") else cfg.optim.grad_check
        self._imag_obs_step_fn = self._imag_obs_step
        self._critic_features_fn = self.mdp.critic_features
        self._reward_fn = self.mdp.reward
        self._soft_term_fn = self.mdp.soft_termination
        self._wm_window_fn = None
        self._wm_graphed = None
        self._ac_graphed = None
        self._collect_pre_graph = None
        self._collect_post_graph = None
        self._collect_warmup = 0
        self._replay_ptr_t = None
        self._col_r_sum = None
        self._col_term_sum = None
        self._col_count = 0
        compile_env = os.environ.get("SUPERMIMIC_COMPILE", "auto").strip().lower()
        use_compile = (
            compile_env in ("1", "true", "yes")
            or (compile_env == "auto" and self.device.type == "cuda" and cfg.num_envs >= 256)
        )
        self._collect_wm_io_fn = None
        if use_compile and hasattr(torch, "compile"):
            if not getattr(self.mdp.kin, "_forward_compiled", False):
                self.mdp.kin.forward = torch.compile(self.mdp.kin.forward)
                self.mdp.kin._forward_compiled = True
            self._wm_step_fn = torch.compile(self.wm.step)
            self._wm_state_error_fn = torch.compile(self.wm.state_error)
            self._policy_forward_fn = torch.compile(self.policy.forward)
            if self._policy_encode_fn is not None:
                self._policy_encode_fn = torch.compile(self._policy_encode_fn)
            self._critic_forward_fn = torch.compile(self.critic.forward)
            self._critic_step_loss_fn = torch.compile(self._critic_step_loss)
            self._critic_targets_fn = torch.compile(returns.critic_targets)
            self._imag_obs_step_fn = torch.compile(self._imag_obs_step)
            if cfg.recovery_enabled:
                self._critic_features_fn = torch.compile(self.mdp.critic_features)
                self._reward_fn = torch.compile(self.mdp.reward)
                self._soft_term_fn = torch.compile(self.mdp.soft_termination)
            if (
                type(self)._predict_world_step is SuperMimicAlgorithm._predict_world_step
                and type(self)._world_context_error is SuperMimicAlgorithm._world_context_error
                and type(self)._finish_world_context is SuperMimicAlgorithm._finish_world_context
                and type(self)._initial_world_context is SuperMimicAlgorithm._initial_world_context
            ):
                self._wm_window_fn = torch.compile(self._wm_window_core)
            if type(self)._endpoint_features is SuperMimicAlgorithm._endpoint_features:
                self._collect_wm_io_fn = torch.compile(self._collect_wm_io_core)

    def state_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.state_dict(),
            "wm": self.wm.state_dict(),
            "critic": self.critic.state_dict(),
            "opt_policy": self.opt_policy.state_dict(),
            "opt_wm": self.opt_wm.state_dict(),
            "opt_critic": self.opt_critic.state_dict(),
            "sim_steps": self.sim_steps,
            "transitions": self.transitions,
            "windows": self.windows,
            "local_counts": {"sim_steps": self.sim_steps, "transitions": self.transitions, "windows": self.windows},
            "global_counts": {
                "sim_steps": self.global_sim_steps,
                "transitions": self.global_transitions,
                "windows": self.global_windows,
            },
            "optimizer_steps": self.optimizer_steps,
            **(
                {"policy_ema": self.policy_ema.state_dict(), "policy_ema_steps": self._policy_ema_steps}
                if getattr(self, "policy_ema", None) is not None
                else {}
            ),
            **(
                {"pi_lr_decay_start": self._pi_lr_decay_start}
                if getattr(self, "_pi_lr_decay_start", None) is not None
                else {}
            ),
        }

    def _checkpoint_modules(self):
        return {"policy": self.policy, "wm": self.wm, "critic": self.critic}

    def validate_state_dict(self, snapshot: dict[str, Any], *, weights_only: bool = False) -> None:
        for name, module in self._checkpoint_modules().items():
            check_module(module, snapshot[name], name)
        if weights_only:
            return
        for name, optimizer in (
            ("opt_policy", self.opt_policy),
            ("opt_wm", self.opt_wm),
            ("opt_critic", self.opt_critic),
        ):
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
            if getattr(self, "policy_ema", None) is not None:
                if "policy_ema" in snapshot:
                    self.policy_ema.load_state_dict(snapshot["policy_ema"])
                    self._policy_ema_steps = int(snapshot.get("policy_ema_steps", 1))
                else:
                    self.policy_ema.load_state_dict(self.policy.state_dict())
                    self._policy_ema_steps = 0
            return
        saved_lrs = {
            opt: [g["lr"] for g in opt.param_groups]
            for opt in (self.opt_policy, self.opt_wm, self.opt_critic)
            if isinstance(opt, torch.optim.Adam)
        }
        self.opt_policy.load_state_dict(snapshot["opt_policy"])
        self.opt_wm.load_state_dict(snapshot["opt_wm"])
        self.opt_critic.load_state_dict(snapshot["opt_critic"])
        use_cap = bool(getattr(self, "_use_cuda_graph", False))
        if self.device.type == "cuda":
            for optimizer in (self.opt_policy, self.opt_wm, self.opt_critic):
                if isinstance(optimizer, torch.optim.Adam):
                    for group, lr0 in zip(optimizer.param_groups, saved_lrs[optimizer]):
                        if group["params"] and all(p.is_cuda and p.is_floating_point() for p in group["params"]):
                            group["fused"] = True
                            if use_cap:
                                group["capturable"] = True
                                if torch.is_tensor(lr0) and group["lr"] is not lr0:
                                    lr0.fill_(float(group["lr"]))
                                    group["lr"] = lr0
                            for param in group["params"]:
                                state = optimizer.state.get(param)
                                if state and torch.is_tensor(state.get("step")):
                                    state["step"] = state["step"].to(device=param.device)
        self.cuda_cache.reset_clock()
        counts = snapshot.get("global_counts", snapshot)
        self.sim_steps, self.global_sim_steps = int(snapshot["sim_steps"]), int(counts["sim_steps"])
        self.transitions, self.global_transitions = int(snapshot["transitions"]), int(counts["transitions"])
        self.windows, self.global_windows = int(snapshot["windows"]), int(counts["windows"])
        self.optimizer_steps = int(snapshot["optimizer_steps"])
        if getattr(self, "policy_ema", None) is not None:
            if "policy_ema" in snapshot:
                self.policy_ema.load_state_dict(snapshot["policy_ema"])
                self._policy_ema_steps = int(snapshot.get("policy_ema_steps", 1))
            else:
                self.policy_ema.load_state_dict(self.policy.state_dict())
                self._policy_ema_steps = 1
        if "pi_lr_decay_start" in snapshot:
            self._pi_lr_decay_start = int(snapshot["pi_lr_decay_start"])

    def training_metrics(self, iteration: int, wm_only_iters: int) -> dict[str, float]:
        return {
            **diagnostics.count_metrics(
                self.transitions,
                self.global_transitions,
                self.windows,
                self.global_windows,
                self.optimizer_steps,
                self.sim_steps,
                self.global_sim_steps,
            ),
            **diagnostics.training_metrics(
                self.cfg,
                self.world_size,
                self._current_lr,
                iteration,
                wm_only_iters,
                self.policy.action_limit,
                self.mdp.max_step_reward,
            ),
        }

    def _goal(self, reference: ReferenceBatch, state: tuple[torch.Tensor, ...]) -> torch.Tensor:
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

    def _clip_gradient_norm(self, stage: str, modules: nn.Module | tuple[nn.Module, ...]) -> torch.Tensor:
        """Clip all parameters belonging to this optimizer with a single norm."""
        parameters = [parameter for module in _as_modules(modules) for parameter in module.parameters()]
        strict = getattr(self, "_grad_check", self.cfg.optim.grad_check) == "strict"
        try:
            norm = nn.utils.clip_grad_norm_(parameters, self.cfg.optim.max_grad_norm, error_if_nonfinite=strict)
        except RuntimeError as exc:
            raise FloatingPointError(f"{stage}: gradient norm is non-finite") from exc
        if getattr(self, "diagnostic_observer", None) is not None:
            self.diagnostic_observer("gradient", self, stage=stage, norm=norm)
        return norm

    @torch.no_grad()
    def _update_policy_ema(self) -> None:
        avg_tensors = [t for t in (*self.policy_ema.parameters(), *self.policy_ema.buffers()) if t.is_floating_point()]
        live_tensors = [t.detach() for t in (*self.policy.parameters(), *self.policy.buffers()) if t.is_floating_point()]
        if self._policy_ema_steps == 0:
            torch._foreach_copy_(avg_tensors, live_tensors)
        else:
            torch._foreach_lerp_(avg_tensors, live_tensors, 1.0 - self.cfg.policy_ema)
        self._policy_ema_steps += 1

    def _mirror_window_batch(self, sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        mirror = getattr(self, "_mirror", None)
        if mirror is None:
            return sample
        count = int(sample["s"].shape[0] * self.cfg.wm_mirror)
        if count <= 0:
            return sample
        mirrored = dict(sample)
        mirrored["s"] = torch.cat((flatten_state(mirror.state(self.unflatten(sample["s"][:count]))), sample["s"][count:]), dim=0)
        mirrored["s1"] = torch.cat((flatten_state(mirror.state(self.unflatten(sample["s1"][:count]))), sample["s1"][count:]), dim=0)
        mirrored["a"] = torch.cat((mirror.actions(sample["a"][:count]), sample["a"][count:]), dim=0)
        mirrored["a_prev"] = torch.cat((mirror.actions(sample["a_prev"][:count]), sample["a_prev"][count:]), dim=0)
        mirrored["xi"] = torch.cat((mirror.xi(sample["xi"][:count]), sample["xi"][count:]), dim=0)
        return mirrored

    def _step_optimizer(self, optimizer, grad_norm: torch.Tensor) -> None:
        if getattr(self, "_grad_check", self.cfg.optim.grad_check) == "device" and grad_norm.is_cuda:
            if isinstance(optimizer, rollout_math.MuonAdam):
                optimizer.step(ok=torch.isfinite(grad_norm))
                return
            if isinstance(optimizer, torch.optim.Adam) and optimizer.param_groups and optimizer.param_groups[0].get("fused", False):
                optimizer.found_inf = (~torch.isfinite(grad_norm)).float()
                try:
                    optimizer.step()
                finally:
                    optimizer.found_inf = None
                return
        optimizer.step()

    def _learning_rate(self, iteration: int) -> float:
        return rollout_math.learning_rate(iteration, self.cfg.optim)

    def _policy_lr_multiplier(self, iteration: int, train_return: float | None = None) -> float:
        optim = self.cfg.optim
        mult = optim.pi_lr_mult
        if mult == 1.0 or (optim.lr_decay_ret <= 0.0 and optim.lr_decay_by <= 0):
            return mult
        if self._pi_lr_decay_start is None:
            reached_ret = optim.lr_decay_ret > 0.0 and train_return is not None and train_return >= optim.lr_decay_ret
            reached_by = optim.lr_decay_by > 0 and iteration >= optim.lr_decay_by
            if reached_ret or reached_by:
                self._pi_lr_decay_start = iteration
        if self._pi_lr_decay_start is None:
            return mult
        progress = min(1.0, max(0.0, (iteration - self._pi_lr_decay_start) / float(optim.lr_decay_len)))
        return mult + (1.0 - mult) * progress

    def set_lr(self, iteration: int, *, train_return: float | None = None) -> float:
        lr = self._learning_rate(iteration)
        self._current_lr = lr
        pi_lr = lr * self._policy_lr_multiplier(iteration, train_return)
        for optimizer, value in ((self.opt_wm, lr), (self.opt_policy, pi_lr), (self.opt_critic, lr)):
            for group in optimizer.param_groups:
                if torch.is_tensor(group["lr"]):
                    group["lr"].fill_(float(value))
                else:
                    group["lr"] = value
        return lr

    def _obs(self, state: tuple[torch.Tensor, ...], action: torch.Tensor, xi: torch.Tensor):
        return self.mdp.obs(state, action, xi)

    def _imag_obs_step(
        self,
        obs_history: torch.Tensor,
        state: tuple[torch.Tensor, ...],
        action: torch.Tensor,
        xi: torch.Tensor,
    ) -> torch.Tensor:
        obs = self.mdp.add_noise(self._obs(state, action, xi))
        return torch.cat((obs_history[:, 1:], obs.unsqueeze(1)), 1)

    def _relative_orientation(self, state, reference: ReferenceBatch, *, noise=False, generator=None):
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

    def _can_use_collect_graph(self) -> bool:
        if not (getattr(self, "_use_cuda_graph", False) and self.device.type == "cuda" and self.distributed is None):
            return False
        if type(self) is not SuperMimicAlgorithm:
            return False
        raw_env = getattr(self.env, "env", None)
        if raw_env is None or not hasattr(raw_env, "step_pre_sim"):
            return False
        if getattr(raw_env.cfg, "backend", None) != "newton" or getattr(raw_env.cfg, "eval_mode", False):
            return False
        if self.buffer.reference is not None:
            return False
        cmd = raw_env.command_manager.get_term("motion")
        if cmd.plan_controller is not None:
            return False
        if hasattr(getattr(raw_env.scene, "terrain", None), "assignment"):
            return False
        if not all(hasattr(a, "reset_masked") for a in raw_env.scene["robot"].actuators.values()):
            return False
        if getattr(self, "_collect_wm_io_fn", None) is None:
            return False
        return True

    def _run_collect_pre(self, raw_env) -> None:
        state = raw_env.state()
        policy_obs = raw_env.obs_buf["supermimic_obs"]
        ep_step = raw_env.episode_length_buf
        self._obs_history.copy_(
            rollout_math.observation_history(
                self._obs_history, policy_obs, ep_step, self.cfg.hist
            )
        )
        plan_ids, phases = self.env.reference_address()
        reference = self.reference.sample(plan_ids, phases, self.cfg.goal_frames)
        goal = self._goal(reference, state)
        self._update_running_norms((self.policy.obs_norm, self.policy.goal_norm), (policy_obs, goal))
        policy_fn = getattr(self, "_policy_forward_fn", self.policy.forward)
        if bool(getattr(self.policy, "relative_orientation_dim", 0)):
            orientation = raw_env.obs_buf.get("supermimic_relative_orientation")
            if orientation is None:
                orientation = self._relative_orientation(state, reference, noise=True)
            action = policy_fn(self._obs_history, goal, None, orientation)
        else:
            action = policy_fn(self._obs_history, goal, None)
        noisy_action = action + self.cfg.action_noise_std * torch.randn_like(action)
        action = clip_action(noisy_action, self.policy.action_limit)
        raw_env.step_pre_sim(action, state=state)

    def _run_collect_post(self, raw_env) -> None:
        executed = raw_env.step_post_sim()
        self.buffer.add_graphed(executed, self._replay_ptr_t)
        inputs, target = self._collect_wm_io_fn(
            executed["s"], executed["s1"], executed["a"], executed["a_prev"], executed["xi"]
        )
        self._update_running_norms((self.wm.in_norm, self.wm.out_norm), (inputs, target))
        self._col_r_sum.add_(executed["r"].mean())
        self._col_term_sum.add_(executed["term"].float().mean())

    def _collect_step_graphed(self) -> None:
        raw_env = self.env.env
        cmd = raw_env.command_manager.get_term("motion")
        if self._collect_pre_graph is None:
            # Warmup 3 eager steps first so buffer schema, obs_history, and compiled kernels are initialized.
            if self._collect_warmup < 3:
                self._collect_warmup += 1
                self.collect_step()
                return
            raw_env.init_graphed_step_buffers()
            self._replay_ptr_t = torch.tensor([self.buffer.ptr], dtype=torch.long, device=self.device)
            self._col_r_sum = torch.zeros((), device=self.device)
            self._col_term_sum = torch.zeros((), device=self.device)
            # Warmup pre/post bodies eagerly once on side stream before capture
            for _ in range(2):
                self._replay_ptr_t.fill_(self.buffer.ptr)
                with torch.no_grad():
                    self._run_collect_pre(raw_env)
                raw_env.step_sim()
                with torch.no_grad():
                    self._run_collect_post(raw_env)
                self.buffer.advance_graphed()
                cmd.sampler.advance_clock_and_maybe_update()
                raw_env.common_step_counter += 1
                self.sim_steps += self.cfg.num_envs
                self.transitions += self.cfg.num_envs
                self.global_sim_steps += self.cfg.num_envs * self.world_size
                self.global_transitions += self.cfg.num_envs * self.world_size
                self._col_count += 1
            self._replay_ptr_t.fill_(self.buffer.ptr)
            torch.cuda.synchronize()
            g_pre = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_pre), torch.no_grad():
                self._run_collect_pre(raw_env)
            g_pre.replay()
            raw_env.step_sim()
            import warp as wp

            g_post = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_post, stream=torch.cuda.Stream(), capture_error_mode="thread_local"), torch.no_grad():
                ws = wp.stream_from_torch(torch.cuda.current_stream())
                with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                    wp.capture_begin(stream=ws, external=True)
                    try:
                        self._run_collect_post(raw_env)
                    finally:
                        self._collect_post_wp_graph = wp.capture_end(stream=ws)
            g_post.replay()
            self._collect_pre_graph = g_pre
            self._collect_post_graph = g_post
            self.buffer.advance_graphed()
            cmd.sampler.advance_clock_and_maybe_update()
            raw_env.common_step_counter += 1
            self.sim_steps += self.cfg.num_envs
            self.transitions += self.cfg.num_envs
            self.global_sim_steps += self.cfg.num_envs * self.world_size
            self.global_transitions += self.cfg.num_envs * self.world_size
            self._col_count += 1
            return

        self._replay_ptr_t.fill_(self.buffer.ptr)
        self._collect_pre_graph.replay()
        raw_env.step_sim()
        self._collect_post_graph.replay()
        self.buffer.advance_graphed()
        cmd.sampler.advance_clock_and_maybe_update()
        raw_env.common_step_counter += 1
        self.sim_steps += self.cfg.num_envs
        self.transitions += self.cfg.num_envs
        self.global_sim_steps += self.cfg.num_envs * self.world_size
        self.global_transitions += self.cfg.num_envs * self.world_size
        self._col_count += 1

    def _flush_graphed_collect_metrics(self) -> None:
        if self._col_count <= 0:
            return
        n = float(self._col_count)
        self.logger.accumulate(
            {
                "Train/reward": (self._col_r_sum / (n * self.mdp.max_step_reward)).detach(),
                "Train/termination": (self._col_term_sum / n).detach(),
            }
        )
        self._col_r_sum.zero_()
        self._col_term_sum.zero_()
        self._col_count = 0
        raw_env = self.env.env
        cmd = raw_env.command_manager.get_term("motion")
        ep = cmd.drain_graph_episode_metrics()
        if ep:
            self.logger.accumulate(
                {
                    "Train/episode_length": ep["ep_len"],
                    "Train/reward_fraction_actual_length": ep["ep_ret_norm"],
                }
            )

    def collect(self, steps: int, *, iteration: int) -> None:
        self._check_physics()
        if steps:
            self.cuda_cache.before_collection(iteration)
        use_graph = self._can_use_collect_graph()
        with self.profiler.record("collection"):
            if use_graph:
                for _ in range(steps):
                    self._collect_step_graphed()
                self._flush_graphed_collect_metrics()
            else:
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

    def _collect_wm_io_core(self, s0_flat, s1_flat, a, a_prev, xi):
        state0 = self.unflatten(s0_flat)
        state1 = self.unflatten(s1_flat)
        target = self.wm.targets(state0, state1, None, None)
        inputs = self.wm.inputs(state0, a, a_prev, self.normalize_xi(xi), None)
        return inputs, target

    def collect_step(self) -> None:
        observation = self.env.observe()
        state = self._as_state(observation.state)
        policy_obs = self._update_collection_history(observation, state)
        with self._prepare_reference(state) as decision:
            executed, reference, context = self._execute_control_step(state, observation, policy_obs, decision)
        with torch.no_grad():
            io_fn = getattr(self, "_collect_wm_io_fn", None)
            if io_fn is not None and not isinstance(executed["s"], tuple):
                inputs, target = io_fn(
                    executed["s"], executed["s1"], executed["a"], executed["a_prev"], executed["xi"]
                )
                state0 = self._as_state(executed["s"])
            else:
                state0 = self._as_state(executed["s"])
                state1 = self._as_state(executed["s1"])
                latent, target = self._endpoint_features(state0, state1, executed, context)
                inputs = self.wm.inputs(
                    state0, executed["a"], executed["a_prev"], self.normalize_xi(executed["xi"]), latent
                )
            self._update_running_norms((self.wm.in_norm, self.wm.out_norm), (inputs, target))
        self.sim_steps += self.cfg.num_envs
        self.transitions += self.cfg.num_envs
        self.global_sim_steps += self.cfg.num_envs * self.world_size
        self.global_transitions += self.cfg.num_envs * self.world_size
        self._collection_metrics(executed, state0, reference)

    def _update_collection_history(self, observation, state):
        policy_obs = observation.policy_observation
        if policy_obs is None:
            policy_obs = self.mdp.add_noise(self._obs(state, observation.previous_action, observation.xi))
        self._obs_history = rollout_math.observation_history(
            self._obs_history, policy_obs, observation.episode_step, self.cfg.hist
        )
        return policy_obs

    def _execute_control_step(self, state, observation, policy_obs, decision):
        plan_ids, phases = self.env.reference_address()
        reference = self.reference.sample(plan_ids, phases, self.cfg.goal_frames)
        goal = self._goal(reference, state)
        self._reference_metrics(plan_ids, reference)
        with torch.no_grad():
            self._update_running_norms(
                (self.policy.obs_norm, self.policy.goal_norm),
                (policy_obs, goal),
            )
            policy_input, context = self._collection_input()
            policy_fn = getattr(self, "_policy_forward_fn", self.policy.forward)
            if bool(getattr(self.policy, "relative_orientation_dim", 0)):
                orientation = observation.relative_orientation
                if orientation is not None:
                    orientation = self._adjust_orientation(orientation, state, reference, decision)
                else:
                    orientation = self._relative_orientation(state, reference, noise=True)
                action = policy_fn(self._obs_history, goal, policy_input, orientation)
            else:
                action = policy_fn(self._obs_history, goal, policy_input)
            noisy_action = action + self.cfg.action_noise_std * torch.randn_like(action)
            # Noise precedes the shared execution bound; Policy.forward stays raw.
            action = clip_action(noisy_action, self.policy.action_limit)
            self.logger.accumulate(diagnostics.collection_action_metrics(noisy_action, self.policy.action_limit))
            executed = self._record_transition(action, plan_ids, decision)
        return executed, reference, context

    def _collection_metrics(self, executed, state0, reference):
        for metrics, counts in diagnostics.collection_metrics(
            executed, state0, reference, self.mdp.max_step_reward, self._mean_tensor
        ):
            self.logger.accumulate(metrics, **counts)

    def _initial_observation_history(self, history):
        """Reconstruct the actor's sensor history from sampled replay states."""
        with torch.no_grad():
            observation = self._obs(self._as_state(history["s"]), history["a_prev"], history["xi"])
        noisy = self.mdp.add_noise(observation)
        actual = rollout_math.replay_history(noisy, history["ep_step"])
        if getattr(self, "diagnostic_observer", None) is not None:
            self.diagnostic_observer("imagined_history", self, history=history, actual=actual)
        return actual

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
        context = {"remaining": remaining, "body_state": body_state} if self.cfg.recovery_enabled else {}
        critic_feat_fn = getattr(self, "_critic_features_fn", self.mdp.critic_features)
        parts = [critic_feat_fn(state, reference, xi_n, **context), goal]
        parts.extend(self._critic_conditioning(state, latent))
        return rollout_math.critic_features(parts, self.critic)

    def _critic_conditioning(self, state, context):
        return ()

    def _wm_modules(self):
        return (self.wm,)

    def _imagination_model(self):
        return getattr(self, "_wm_step_fn", self.wm.step), {}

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

    def _actor_critic_body(self, seed, history) -> dict[str, torch.Tensor]:
        start = self._prepare_imagination(seed, history)
        with self._frozen_predictors():
            trajectory = self._rollout_imagination(start)
            outcome = self._compute_imagined_returns(start, trajectory)
            metrics = self._optimize_actor(start, trajectory, outcome)
        batch = self._critic_training_batch(start, trajectory, outcome)
        metrics.update(self._fit_critic_epochs(*batch))
        return metrics

    def update_actor_critic(self) -> dict[str, torch.Tensor]:
        """Optimize the policy through imagined dynamics, then fit its value function."""
        self._check_physics()
        with self.profiler.record("actor"):
            proposal = {"bin_probabilities": self.sampler.actor_probabilities} if self.sampler is not None else {}
            seed, history = self.buffer.sample_starts(
                self.cfg.policy_batch_size, self.cfg.hist, self.cfg.horizon, self.motion, **proposal
            )
            if getattr(self, "_use_cuda_graph", False):
                if self._ac_graphed is None:
                    self._ac_graphed = rollout_math.GraphedStep(self._actor_critic_body, warmup=3)
                was_captured = self._ac_graphed.graph is not None
                metrics = self._ac_graphed(seed, history)
                if was_captured:
                    self.optimizer_steps += 1 + self.cfg.critic_epochs * self.cfg.critic_minibatches
                    if getattr(self, "policy_ema", None) is not None:
                        self._policy_ema_steps += 1
                return metrics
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
        xi_n = self.normalize_xi(seed["xi"])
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
            for module, (training, gradients) in zip(frozen_modules, frozen_state, strict=True):
                module.train(training)
                for parameter, requires_grad in zip(module.parameters(), gradients, strict=True):
                    parameter.requires_grad_(requires_grad)

    def _rollout_imagination(self, start):
        state, reference = start.state, start.reference
        obs_history, goal = start.history, start.goal
        action_prev, xi = start.seed["a_prev"], start.seed["xi"]
        model_step, checkpoint_context = self._imagination_model()
        recompute_mode = getattr(self, "_actor_recompute", self.cfg.actor_recompute)
        policy_forward, model_step = rollout_math.recompute_functions(
            getattr(self, "_policy_forward_fn", self.policy.forward), model_step, checkpoint_context, recompute_mode
        )
        obs_step_fn = getattr(self, "_imag_obs_step_fn", self._imag_obs_step)
        context = self._imagination_context(start.seed)
        trajectory = ImaginedTrajectory.empty(context)
        use_rel_ori = bool(getattr(self.policy, "relative_orientation_dim", 0))
        batch_ref_goals = (
            self.device.type == "cuda"
            and self.cfg.goal_mode == "reference"
            and type(self)._advance_imagination is SuperMimicAlgorithm._advance_imagination
            and type(self)._goal is SuperMimicAlgorithm._goal
        )
        future_goals = None
        future_ref_R = None
        encoded_goals = None
        if batch_ref_goals:
            rollout_ids, future_phases = rollout_math.reference_grid(
                start.plan_ids, start.phases, 1, self.cfg.horizon + 1, self.device
            )
            future_refs = self.reference.sample(rollout_ids, future_phases, self.cfg.goal_frames)
            future_goals = future_refs.goal("reference")
            future_ref_R = future_refs.now.R
            encode_fn = getattr(self, "_policy_encode_fn", None)
            if encode_fn is not None and not getattr(self.policy, "perception_dim", 0):
                all_step_goals = torch.cat((goal.unsqueeze(0), future_goals[:-1]), dim=0)
                if recompute_mode != "none":
                    encoded_goals = torch.utils.checkpoint.checkpoint(
                        encode_fn, all_step_goals, use_reentrant=False, preserve_rng_state=False
                    )
                else:
                    encoded_goals = encode_fn(all_step_goals)
        for step in range(self.cfg.horizon):
            next_reference = (
                None
                if batch_ref_goals
                else self.reference.sample(start.plan_ids, start.phases + step + 1, self.cfg.goal_frames)
            )
            encoded = None if encoded_goals is None else encoded_goals[step]
            if use_rel_ori:
                # Use this pre-action predicted state/frame. Pass the tensor
                # explicitly so recomputation cannot read a later reference.
                if batch_ref_goals:
                    ref_R = start.reference.now.R if step == 0 else future_ref_R[step - 1]
                    orientation = relative_root_orientation(state[1], ref_R)
                    orientation = orientation + (2.0 * torch.rand_like(orientation) - 1.0) * self.mdp.noise_cfg.relative_orientation
                else:
                    orientation = self._relative_orientation(state, reference, noise=True)
                raw_action = (
                    policy_forward(obs_history, goal, self._actor_context(context), orientation, encoded)
                    if encoded is not None
                    else policy_forward(obs_history, goal, self._actor_context(context), orientation)
                )
            else:
                raw_action = (
                    policy_forward(obs_history, goal, self._actor_context(context), None, encoded)
                    if encoded is not None
                    else policy_forward(obs_history, goal, self._actor_context(context))
                )
            action = clip_action(raw_action, self.policy.action_limit)
            cot_clip = float(getattr(self.cfg.optim, "cot_clip", 0.0))
            if cot_clip > 0.0:
                action = rollout_math.clip_rows_to_median(action, cot_clip)
            trajectory.record_action_bounds(raw_action, self.policy.action_limit)
            state = self._advance_imagination(
                model_step, state, action, action_prev, start.normalized_xi, context, step, next_reference
            )
            obs_history = obs_step_fn(obs_history, state, action, xi)
            if batch_ref_goals:
                goal = future_goals[step]
            else:
                reference = next_reference
                goal = self._goal(reference, state)
            trajectory.append_frame(state, action, action_prev, goal)
            action_prev = action
        return trajectory

    def _compute_imagined_returns(self, start, trajectory):
        horizon, batch = self.cfg.horizon, self.cfg.policy_batch_size
        rollout_ids, future_phases = rollout_math.reference_grid(
            start.plan_ids, start.phases, 1, horizon + 1, self.device
        )
        rollout_reference = self.reference.sample(rollout_ids.flatten(), future_phases.flatten(), bodies=True)
        rewards, termination, bodies, tail_context = returns.score_transitions(
            trajectory,
            start.seed,
            rollout_reference,
            self.mdp,
            horizon,
            batch,
            self.device,
            self.cfg.recovery_enabled,
            reward_fn=getattr(self, "_reward_fn", None),
            soft_term_fn=getattr(self, "_soft_term_fn", None),
        )
        rollout_valid = rollout_reference.valid.view(horizon, batch)
        source_valid = torch.cat((start.reference.valid[None], rollout_valid[:-1]), dim=0)
        valid_reference = start.reference.valid[None] & source_valid
        clip_finished = rollout_reference.expiry.episode_end.view(horizon, batch)
        discounted = returns.discounted_rewards(
            rewards,
            termination,
            valid_reference,
            clip_finished,
            self.cfg.gamma,
            self.device,
            loop_cumprod=getattr(self, "_use_cuda_graph", False),
        )
        tail_reference = ReferenceBatch(
            now=rollout_reference.now.slice_rows((horizon - 1) * batch, horizon * batch),
            future=None,
            valid=rollout_valid[-1],
            expiry=rollout_reference.expiry,
            action_dim=rollout_reference.action_dim,
            goal_indices=rollout_reference.goal_indices,
            goal_joint_vel_scale=rollout_reference.goal_joint_vel_scale,
        )
        tail_input = self._critic_input(
            trajectory.states[-1],
            tail_reference,
            start.normalized_xi,
            trajectory.goals[-1],
            self._critic_context(trajectory.context),
            **tail_context,
        )
        final_critic = getattr(self, "_critic_forward_fn", self.critic.forward)(tail_input)
        return discounted.with_bootstrap(
            valid_reference,
            bodies,
            final_critic,
            self._bootstrap_value(final_critic),
            self.cfg.gamma,
            rollout_reference=rollout_reference,
        )

    def _optimize_actor(self, start, trajectory, outcome):
        replay_weight = start.seed["sampling_weight"] if self.sampler is not None else 1.0
        actor_loss = -(outcome.total * replay_weight).mean()
        self.opt_policy.zero_grad(set_to_none=True)
        actor_loss.backward()
        self._average_gradients(self.policy)
        actor_grad = self._clip_gradient_norm("actor update", self.policy)
        nn.utils.clip_grad_value_(self.policy.parameters(), self.cfg.optim.actor_grad_value_clip)
        self._step_optimizer(self.opt_policy, actor_grad)
        self.optimizer_steps += 1
        if getattr(self, "policy_ema", None) is not None:
            self._update_policy_ema()

        return diagnostics.actor_metrics(
            trajectory,
            outcome,
            actor_loss,
            actor_grad,
            replay_weight,
            self.mdp.max_step_reward,
            self.cfg.gamma,
            self.cfg.bound_bootstrap_value,
        )

    @torch.no_grad()
    def _critic_training_batch(self, start, trajectory, outcome):
        horizon, batch = self.cfg.horizon, self.cfg.policy_batch_size
        replay_weight = start.seed["sampling_weight"] if self.sampler is not None else 1.0
        states_with_seed = returns.prepend_seed_states(start.state, trajectory.states)
        if outcome.rollout_reference is not None:
            seed_reference = self.reference.sample(start.plan_ids, start.phases, bodies=True)
            critic_reference = ReferenceBatch(
                now=ReferenceState.concat_rows(seed_reference.now, outcome.rollout_reference.now),
                future=None,
                valid=torch.cat((seed_reference.valid, outcome.rollout_reference.valid), dim=0),
                expiry=outcome.rollout_reference.expiry,
                action_dim=seed_reference.action_dim,
                goal_indices=seed_reference.goal_indices,
                goal_joint_vel_scale=seed_reference.goal_joint_vel_scale,
            )
        else:
            ids_with_seed, phases_with_seed = rollout_math.reference_grid(
                start.plan_ids, start.phases, 0, horizon + 1, self.device
            )
            critic_reference = self.reference.sample(ids_with_seed.flatten(), phases_with_seed.flatten(), bodies=True)
        flat_states, xi_frames, goal_frames = rollout_math.critic_frames(
            states_with_seed, start.normalized_xi, start.goal, trajectory.goals, horizon
        )
        critic_condition = self._critic_context(trajectory.context, history=True)
        critic_context = {}
        if self.cfg.recovery_enabled:
            critic_context = returns.critic_recovery_context(
                start.seed,
                start.state,
                outcome.bodies,
                horizon,
                batch,
                self.device,
                self.mdp.kin,
                self.mdp.mdp_cfg.recovery,
                self.mdp.timing,
            )
        critic_x = self._critic_input(
            flat_states, critic_reference, xi_frames, goal_frames, critic_condition, **critic_context
        ).view(horizon + 1, batch, -1)
        norm_input = self._critic_normalization_features(critic_x.flatten(0, 1))
        valid_states = torch.cat((start.reference.valid[None], outcome.valid), 0)
        if getattr(self, "_use_cuda_graph", False) and self.distributed is None:
            mask_f = valid_states.flatten().to(dtype=norm_input.dtype)
            n_valid = mask_f.sum()
            denom = n_valid.clamp_min(1.0)
            b_mean = (norm_input * mask_f[:, None]).sum(0) / denom
            b_var = ((norm_input - b_mean).square() * mask_f[:, None]).sum(0) / denom
            self.critic.norm.update_moments(b_mean, b_var, n_valid)
        else:
            self._update_running_norms((self.critic.norm,), (norm_input[valid_states.flatten()],))
        values = self._bootstrap_value(getattr(self, "_critic_forward_fn", self.critic.forward)(critic_x))
        return getattr(self, "_critic_targets_fn", returns.critic_targets)(
            critic_x,
            values,
            outcome.rewards,
            outcome.termination,
            outcome.valid,
            replay_weight,
            self.cfg.gamma,
            self.cfg.gae_lambda,
        )

    def _critic_step_loss(self, inputs, targets, valid, weights):
        prediction = self.critic(inputs)
        return returns.critic_loss(prediction, targets, valid, weights, self.cfg.horizon)

    def _fit_critic_epochs(self, critic_inputs, target_values, valid_critic, critic_weight):
        count = critic_inputs.shape[0]
        minibatch = max(1, count // self.cfg.critic_minibatches)
        critic_loss = torch.zeros((), device=self.device)
        step_loss_fn = getattr(self, "_critic_step_loss_fn", self._critic_step_loss)
        for _ in range(self.cfg.critic_epochs):
            permutation = torch.randperm(count, device=self.device)
            for index in range(self.cfg.critic_minibatches):
                selected = permutation[index * minibatch : (index + 1) * minibatch]
                if selected.numel() == 0:
                    continue
                critic_loss = step_loss_fn(
                    critic_inputs[selected],
                    target_values[selected],
                    valid_critic[selected],
                    critic_weight[selected],
                )
                self.opt_critic.zero_grad(set_to_none=True)
                critic_loss.backward()
                self._average_gradients(self.critic)
                critic_grad = self._clip_gradient_norm("critic update", self.critic)
                self._step_optimizer(self.opt_critic, critic_grad)
                self.optimizer_steps += 1
        return {"Loss/critic": critic_loss.detach(), "Gradient/critic": critic_grad.detach()}

    def _initial_world_context(self, sample):
        return None

    def _predict_world_step(self, state, sample, step, context):
        xi_n = sample["_xi_n"][:, step] if "_xi_n" in sample else self.normalize_xi(sample["xi"][:, step])
        return getattr(self, "_wm_step_fn", self.wm.step)(state, sample["a"][:, step], sample["a_prev"][:, step], xi_n), None

    def _world_context_error(self, sample, step, context, std, mask, losses, errors):
        pass

    def _finish_world_context(self, sample, window, context, losses):
        return {}

    def _wm_window_core(self, s0, a, a_prev, xi, s1, mask, window):
        xi_n = self.normalize_xi(xi)
        state = self.unflatten(s0)
        targets = self.unflatten(s1)
        std = torch.maximum(self._norm_std(self.wm.out_norm), self._floor)
        preds = []
        for step in range(window):
            state = self.wm.step(state, a[:, step], a_prev[:, step], xi_n[:, step])
            preds.append(state)
        stacked = tuple(torch.stack([frame[i] for frame in preds], dim=1) for i in range(6))
        errors = self.wm.state_error(stacked, targets)
        state_dim = getattr(self, "_wm_phys_dim", self.layout.state_dim)
        phys = errors[..., :state_dim]
        phys_sq_all = phys.square()
        losses = (phys_sq_all.sum(-1) * mask).sum(0)
        normalized_errors = ((phys / std[..., :state_dim]).square().mean(-1).detach() * mask).sum(0)
        physical_errors = (phys_sq_all.mean(-1).detach() * mask).sum(0)
        return state, losses, normalized_errors, physical_errors

    def _world_model_rollout(self, sample, window):
        wm_window_fn = getattr(self, "_wm_window_fn", None)
        if wm_window_fn is not None and not isinstance(sample["s"], tuple):
            state, losses_t, norm_t, phys_t = wm_window_fn(
                sample["s"][:, 0],
                sample["a"],
                sample["a_prev"],
                sample["xi"],
                sample["s1"],
                sample["mask"],
                window,
            )
            return {
                "state": state,
                "latent": None,
                "losses": list(losses_t.unbind(0)),
                "normalized_errors": list(norm_t.unbind(0)),
                "physical_errors": list(phys_t.unbind(0)),
                "latent_errors": [],
                "scan_metrics": {},
            }
        if "_xi_n" not in sample:
            sample = {**sample, "_xi_n": self.normalize_xi(sample["xi"])}
        state = self._as_state(sample["s"][:, 0])
        context = self._initial_world_context(sample)
        losses, normalized_errors, physical_errors, latent_errors = [], [], [], []
        std = torch.maximum(self._norm_std(self.wm.out_norm), self._floor)
        for step in range(window):
            mask = sample["mask"][:, step]
            state, context = self._predict_world_step(state, sample, step, context)
            error = getattr(self, "_wm_state_error_fn", self.wm.state_error)(state, self._as_state(sample["s1"][:, step]))
            self._world_context_error(sample, step, context, std, mask, losses, latent_errors)
            loss, normalized, physical = diagnostics.step_errors(error, std, getattr(self, "_wm_phys_dim", self.layout.state_dim), mask)
            losses.append(loss)
            normalized_errors.append(normalized)
            physical_errors.append(physical)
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
            proposal = {}
            if self.sampler is not None:
                proposal = {"motion": self.motion, "bin_probabilities": self.sampler.wm_probabilities}
            sample = self.buffer.sample_windows(self.cfg.wm_batch_size, self.cfg.wm_window, **proposal)
            if self.sampler is not None:
                sample = rollout_math.weight_window_masks(sample)
            batch = self.cfg.wm_batch_size
            if getattr(self, "_use_cuda_graph", False) and self._wm_window_fn is not None:
                if self._wm_graphed is None:
                    self._wm_graphed = rollout_math.GraphedStep(self._wm_update_body, warmup=3)
                metrics = self._wm_graphed(sample)
                self.optimizer_steps += 1
                self.windows += batch
                self.global_windows += batch * self.world_size
                return metrics
            metrics = self._wm_update_body(sample)
            self.optimizer_steps += 1
            self.windows += batch
            self.global_windows += batch * self.world_size
            return metrics

    def _wm_update_body(self, sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        sample = self._mirror_window_batch(sample)
        rollout = self._world_model_rollout(sample, self.cfg.wm_window)
        batch = self.cfg.wm_batch_size
        loss = returns.world_window_loss(rollout["losses"], batch)
        predicted = self._wm_modules()
        self.opt_wm.zero_grad(set_to_none=True)
        gradient_context = self._before_world_backward(rollout, batch)
        loss.backward()
        self._average_gradients(predicted)
        cap_metrics = self._after_world_backward(gradient_context)
        grad_norm = self._clip_gradient_norm("world model update", predicted)
        self._step_optimizer(self.opt_wm, grad_norm)
        metrics = diagnostics.world_model_metrics(
            rollout,
            sample["mask"],
            self.cfg.wm_window,
            loss,
            grad_norm,
        )
        metrics.update(self._world_metrics(rollout, sample, cap_metrics))
        return metrics

    def world_model_diagnostics(self, horizons: tuple[int, ...] = (1, 8, 32)) -> dict[str, torch.Tensor]:
        wanted = min(max(horizons), int(self.buffer.size))
        if wanted < min(horizons):
            return {}
        sample = self.buffer.sample_windows(self.cfg.wm_batch_size, wanted)
        return self._diagnose_sample(sample, wanted, horizons)

    def _diagnose_sample(self, sample, wanted, horizons):
        metrics = {}
        std = torch.maximum(self._norm_std(self.wm.out_norm), self._floor)
        had_compiled_step = hasattr(self, "_wm_step_fn")
        compiled_step = getattr(self, "_wm_step_fn", self.wm.step)
        if had_compiled_step:
            self._wm_step_fn = self.wm.step
        try:
            with torch.no_grad():
                state = self._as_state(sample["s"][:, 0])
                context = self._initial_world_context(sample)
                for step in range(wanted):
                    state, context = self._predict_world_step(state, sample, step, context)
                    target = self._as_state(sample["s1"][:, step])
                    error = self.wm.state_error(state, target)
                    metrics.update(
                        diagnostics.horizon_errors(
                            error,
                            std,
                            sample["mask"][:, step],
                            self.layout,
                            step + 1,
                            horizons,
                        )
                    )
        finally:
            if had_compiled_step:
                self._wm_step_fn = compiled_step
        return metrics
