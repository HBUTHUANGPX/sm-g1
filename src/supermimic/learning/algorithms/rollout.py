"""Frame assembly and deterministic rollout operations."""

import math
from functools import partial

import torch
from torch.utils.checkpoint import checkpoint


def observation_history(history, policy_obs, episode_step, length):
    fresh = episode_step == 0
    if history is None:
        history = policy_obs.unsqueeze(1).expand(-1, length, -1).clone()
    else:
        shifted = torch.cat((history[:, 1:], policy_obs.unsqueeze(1)), 1)
        history = torch.where(fresh[:, None, None], policy_obs.unsqueeze(1), shifted)
    return history


def replay_history(noisy, episode_steps):
    # Replay clamps missing predecessors to the oldest retained frame.
    # Reuse that frame's noisy observation, including when it is the seed,
    # just as collection repeats one already-noisy observation on reset.
    # Keep the original draw shape/RNG budget; real history slots retain
    # their exact draws. Episode steps also handle an overwritten ring edge.
    episode_steps = episode_steps.long()
    source = noisy.shape[1] - 1 - (episode_steps[:, -1:] - episode_steps)
    return noisy.gather(1, source[..., None].expand_as(noisy))


def recompute_functions(policy_forward, model_step, checkpoint_context, mode):
    # These calls are deterministic and only read normalization state.
    # Noise, camera queues and geometry remain outside recomputation.
    if mode != "none":
        policy_forward = partial(
            checkpoint,
            policy_forward,
            use_reentrant=False,
            preserve_rng_state=False,
        )
    if mode == "full":
        model_step = partial(
            checkpoint,
            model_step,
            use_reentrant=False,
            preserve_rng_state=False,
            **checkpoint_context,
        )
    return policy_forward, model_step


def reference_grid(plan_ids, phases, start, stop, device):
    offsets = torch.arange(start, stop, device=device)[:, None]
    future_phases = phases[None] + offsets
    return plan_ids[None].expand_as(future_phases), future_phases


def critic_features(parts, critic):
    result = torch.cat(parts, -1)
    expected = getattr(critic, "in_dim", result.shape[-1])
    if result.shape[-1] != expected:
        raise ValueError(f"critic input width {result.shape[-1]} does not match Critic({expected}); ")
    return result


def critic_frames(states_with_seed, xi_n, goal0, goals, horizon):
    goals_with_seed = torch.cat((goal0.unsqueeze(0), torch.stack(goals)), 0)
    xi_with_seed = xi_n.unsqueeze(0).expand(horizon + 1, -1, -1)
    flat_states = tuple(value.flatten(0, 1) for value in states_with_seed)
    return flat_states, xi_with_seed.flatten(0, 1), goals_with_seed.flatten(0, 1)


def validate_goal_width(policy, per_frame, goal_frames):
    goal_dim = per_frame * goal_frames
    if getattr(policy, "goal_norm", None) is not None and policy.goal_norm.mean.numel() != goal_dim:
        raise ValueError(
            f"policy goal dimension {policy.goal_norm.mean.numel()} does not match {per_frame}*goal_frames={goal_dim}"
        )


def learning_rate(iteration, optim):
    if iteration >= optim.lr_decay_iters:
        return optim.lr * optim.lr_scale * optim.lr_floor
    phase = 0.5 * (1.0 + math.cos(math.pi * iteration / optim.lr_decay_iters))
    return optim.lr * optim.lr_scale * (optim.lr_floor + (1.0 - optim.lr_floor) * phase)


def weight_window_masks(sample):
    # Replay caps the actual rank-local proposal. Importance
    # weights retain the global bin objective under DDP averaging.
    return {
        **sample,
        "mask": sample["mask"] * sample["sampling_weight"][:, None],
    }


class StateMirror:
    """Left-right sagittal-plane mirror for world-model data augmentation (M = diag(1, -1, 1))."""

    def __init__(self, joint_names, layout, device):
        names = list(joint_names)
        perm, sign = [], []
        for name in names:
            partner = name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
            perm.append(names.index(partner))
            sign.append(-1.0 if ("_roll_" in name or "_yaw_" in name) else 1.0)
        self.perm = torch.tensor(perm, dtype=torch.long, device=device)
        self.sign = torch.tensor(sign, dtype=torch.float32, device=device)
        self.action_indices = layout.action_indices
        if tuple(self.action_indices) == tuple(range(len(names))):
            self.act_perm = self.perm
            self.act_sign = self.sign
        else:
            act_map = {joint_idx: slot for slot, joint_idx in enumerate(self.action_indices)}
            self.act_perm = torch.tensor([act_map[perm[j]] for j in self.action_indices], dtype=torch.long, device=device)
            self.act_sign = torch.tensor([sign[j] for j in self.action_indices], dtype=torch.float32, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=torch.float32, device=device))
        self.layout = layout

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def actions(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.act_perm] * self.act_sign

    def state(self, S: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        p, R, v, w, q, qd = S
        M = self.M
        return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        out[..., self.layout.calibration] = self.joints(xi[..., self.layout.calibration])
        out[..., self.layout.com.start + 1] = -xi[..., self.layout.com.start + 1]
        return out


class MuonAdam:
    """Muon on hidden Linear weight matrices of given MLPs, Adam on first/last layers and vectors."""

    def __init__(self, model, mlps, lr: float, betas=(0.9, 0.95), *, fused: bool = False, capturable: bool = False):
        hidden = {
            id(layer.weight)
            for mlp in mlps
            for layer in [m for m in mlp.modules() if isinstance(m, torch.nn.Linear)][1:-1]
        }
        muon_params = [p for p in model.parameters() if id(p) in hidden and p.requires_grad]
        adam_params = [p for p in model.parameters() if id(p) not in hidden and p.requires_grad]
        self.capturable = bool(capturable)
        if self.capturable:
            dev = muon_params[0].device if muon_params else adam_params[0].device
            self.muon = (
                torch.optim.Muon(
                    muon_params, lr=torch.tensor(float(lr), device=dev), weight_decay=0.0, adjust_lr_fn="match_rms_adamw"
                )
                if muon_params
                else None
            )
            self.adam = torch.optim.Adam(
                adam_params, lr=torch.tensor(float(lr), device=dev), betas=betas, fused=True, capturable=True
            )
        else:
            self.muon = (
                torch.optim.Muon(muon_params, lr=lr, weight_decay=0.0, adjust_lr_fn="match_rms_adamw")
                if muon_params
                else None
            )
            adam_kw = {"fused": True} if fused else {}
            self.adam = torch.optim.Adam(adam_params, lr=lr, betas=betas, **adam_kw)

    @property
    def param_groups(self):
        return (self.muon.param_groups if self.muon is not None else []) + self.adam.param_groups

    @property
    def state(self):
        return {**(self.muon.state if self.muon is not None else {}), **self.adam.state}

    def zero_grad(self, set_to_none: bool = True):
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _muon_step_tensor_lr(self, ok: torch.Tensor | None = None):
        if self.muon is None:
            return
        from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

        for g in self.muon.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.muon.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                buf = st["momentum_buffer"]
                if ok is None:
                    buf.lerp_(p.grad, 1.0 - g["momentum"])
                else:
                    buf.copy_(torch.where(ok, buf.lerp(p.grad, 1.0 - g["momentum"]), buf))
                update = p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf
                update = _zeropower_via_newtonschulz(update, g["ns_coefficients"], g["ns_steps"], g["eps"])
                ratio = _adjust_lr(1.0, g["adjust_lr_fn"], p.shape)
                d = update.to(p.dtype) * (g["lr"] * -ratio)
                p.add_(d if ok is None else torch.where(ok, d, 0.0))

    @torch.no_grad()
    def step(self, ok: torch.Tensor | None = None):
        if ok is not None:
            for p in [p for g in self.param_groups for p in g["params"]]:
                if p.grad is not None:
                    p.grad.copy_(torch.where(ok, p.grad, 0.0))
            if self.muon is not None:
                if self.capturable:
                    self._muon_step_tensor_lr(ok)
                else:
                    ps = [p for g in self.muon.param_groups for p in g["params"] if p.grad is not None]
                    for p in ps:
                        self.muon.state[p].setdefault(
                            "momentum_buffer", torch.zeros_like(p.grad, memory_format=torch.preserve_format)
                        )
                    bufs = [self.muon.state[p]["momentum_buffer"] for p in ps]
                    keep = [t.clone() for t in (*ps, *bufs)]
                    self.muon.step()
                    for t, k in zip((*ps, *bufs), keep):
                        t.copy_(torch.where(ok, t, k))
            if self.adam.param_groups and self.adam.param_groups[0].get("fused", False):
                self.adam.found_inf = (~ok).float()
                try:
                    self.adam.step()
                finally:
                    self.adam.found_inf = None
            else:
                self.adam.step()
            return
        if self.muon is not None:
            if self.capturable:
                self._muon_step_tensor_lr()
            else:
                self.muon.step()
        self.adam.step()

    def state_dict(self):
        return {"muon": self.muon.state_dict() if self.muon is not None else None, "adam": self.adam.state_dict()}

    def load_state_dict(self, sd: dict):
        lrs = [g["lr"] for g in self.param_groups]
        adam_fused = bool(self.adam.param_groups and self.adam.param_groups[0].get("fused", False))
        if self.muon is not None and sd.get("muon") is not None:
            self.muon.load_state_dict(sd["muon"])
        self.adam.load_state_dict(sd["adam"])
        for g in self.adam.param_groups:
            if adam_fused and g["params"] and all(p.is_cuda and p.is_floating_point() for p in g["params"]):
                g["fused"] = True
                for param in g["params"]:
                    st = self.adam.state.get(param)
                    if st and torch.is_tensor(st.get("step")):
                        st["step"] = st["step"].to(device=param.device)
            if self.capturable:
                g["capturable"] = True
        if self.capturable:
            for g, lr0 in zip(self.param_groups, lrs):
                if torch.is_tensor(lr0) and g["lr"] is not lr0:
                    lr0.fill_(float(g["lr"]))
                    g["lr"] = lr0


def _copy_nested(dst, src):
    if torch.is_tensor(dst):
        dst.copy_(src)
    elif isinstance(dst, dict):
        for k, v in dst.items():
            _copy_nested(v, src[k])
    elif isinstance(dst, (list, tuple)):
        for d, s in zip(dst, src):
            _copy_nested(d, s)


def _clone_nested(x):
    if torch.is_tensor(x):
        return x.detach().clone()
    if isinstance(x, dict):
        return {k: _clone_nested(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(_clone_nested(v) for v in x)
    if isinstance(x, list):
        return [_clone_nested(v) for v in x]
    return x


class GraphedStep:
    """Capture a fixed-shape CUDA training step with static input buffers and replay it."""

    def __init__(self, fn, warmup: int = 3):
        self.fn = fn
        self.warmup = warmup
        self.calls = 0
        self.graph = None
        self.static_in = None
        self.static_out = None

    def __call__(self, *inputs):
        if self.static_in is None:
            self.static_in = _clone_nested(inputs)
        else:
            _copy_nested(self.static_in, inputs)
        self.calls += 1
        if self.calls <= self.warmup:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                out = self.fn(*self.static_in)
            torch.cuda.current_stream().wait_stream(side)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_out = self.fn(*self.static_in)
            torch.cuda.synchronize()
        self.graph.replay()
        return _clone_nested(self.static_out)


class _ClipRowsToMedian(torch.autograd.Function):
    """Identity forward; backward clips each row cotangent L2 norm to kappa * batch median."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, kappa: float) -> torch.Tensor:
        ctx.kappa = float(kappa)
        return x

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        g_clean = torch.where(torch.isfinite(g), g, 0.0)
        nrm = g_clean.float().pow(2).sum(dim=-1).sqrt()
        med = nrm.median()
        thr = ctx.kappa * med
        scale = torch.clamp(thr / (nrm + 1e-30), max=1.0).to(g.dtype)
        return g_clean * scale.unsqueeze(-1), None


def clip_rows_to_median(x: torch.Tensor, kappa: float) -> torch.Tensor:
    if kappa <= 0.0:
        return x
    return _ClipRowsToMedian.apply(x, kappa)
