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

    def __init__(self, model, mlps, lr: float, betas=(0.9, 0.95), *, fused: bool = False):
        hidden = {
            id(layer.weight)
            for mlp in mlps
            for layer in [m for m in mlp.modules() if isinstance(m, torch.nn.Linear)][1:-1]
        }
        muon_params = [p for p in model.parameters() if id(p) in hidden and p.requires_grad]
        adam_params = [p for p in model.parameters() if id(p) not in hidden and p.requires_grad]
        self.muon = torch.optim.Muon(muon_params, lr=lr, weight_decay=0.0, adjust_lr_fn="match_rms_adamw")
        adam_kw = {"fused": True} if fused else {}
        self.adam = torch.optim.Adam(adam_params, lr=lr, betas=betas, **adam_kw)

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adam.param_groups

    def zero_grad(self, set_to_none: bool = True):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, ok: torch.Tensor | None = None):
        if ok is not None:
            for p in (*[p for g in self.muon.param_groups for p in g["params"]], *[p for g in self.adam.param_groups for p in g["params"]]):
                if p.grad is not None:
                    p.grad.copy_(torch.where(ok, p.grad, 0.0))
            ps = [p for g in self.muon.param_groups for p in g["params"] if p.grad is not None]
            for p in ps:
                self.muon.state[p].setdefault("momentum_buffer", torch.zeros_like(p.grad, memory_format=torch.preserve_format))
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
        self.muon.step()
        self.adam.step()

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adam": self.adam.state_dict()}

    def load_state_dict(self, sd: dict):
        self.muon.load_state_dict(sd["muon"])
        self.adam.load_state_dict(sd["adam"])
