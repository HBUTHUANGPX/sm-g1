"""Imagined rollout tensors, recovery clocks and return targets."""

from dataclasses import dataclass
from typing import Any

import torch

from supermimic.data.reference import ReferenceBatch
from supermimic.tasks.tracking.recovery import remaining_protection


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

    @classmethod
    def empty(cls, context):
        return cls([], [], [], [], context, [], [])

    def record_action_bounds(self, raw_action, limit):
        magnitude = raw_action.detach().abs()
        self.clip_counts.append((magnitude > limit).sum())
        self.action_maxima.append(magnitude.amax())

    def append_frame(self, state, action, previous, goal):
        self.states.append(state)
        self.actions.append(action)
        self.previous_actions.append(previous)
        self.goals.append(goal)


@dataclass
class DiscountedRewards:
    rewards: torch.Tensor
    termination: torch.Tensor
    survival_at_step: torch.Tensor
    survival: torch.Tensor
    discounted_reward: torch.Tensor

    def with_bootstrap(self, valid, bodies, tail_value, bounded_tail_value, gamma, *, rollout_reference=None):
        horizon = self.rewards.shape[0]
        bootstrap = (gamma**horizon) * self.survival * bounded_tail_value
        return ImaginedReturns(
            self.rewards,
            self.termination,
            valid,
            bodies,
            self.survival_at_step,
            self.survival,
            tail_value,
            self.discounted_reward,
            bootstrap,
            self.discounted_reward + bootstrap,
            rollout_reference,
        )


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
    rollout_reference: ReferenceBatch | None = None


def critic_targets(critic_x, values, rewards, termination, valid_reference, replay_weight, gamma, gae_lambda):
    returns = values[-1]
    targets_descending = []
    for step in range(rewards.shape[0] - 1, -1, -1):
        returns = rewards[step].detach() + gamma * (1.0 - termination[step].detach()) * (
            (1.0 - gae_lambda) * values[step + 1] + gae_lambda * returns
        )
        targets_descending.append(returns)
    targets = torch.stack(targets_descending[::-1])
    critic_inputs = critic_x[:-1].reshape(-1, critic_x.shape[-1])
    target_values = targets.reshape(-1)
    valid_critic = valid_reference.reshape(-1)
    critic_weight = (torch.ones_like(valid_reference, dtype=targets.dtype) * replay_weight).reshape(-1)
    return critic_inputs, target_values, valid_critic, critic_weight


def discounted_rewards(rewards, termination, valid_reference, clip_finished, gamma, device, *, loop_cumprod: bool = False):
    horizon, batch = rewards.shape
    rewards = torch.where(valid_reference, rewards, 0.0)
    termination = torch.where(clip_finished, 1.0, termination)
    if loop_cumprod:
        one_minus = 1.0 - termination
        cur = torch.ones(batch, device=device, dtype=rewards.dtype)
        surv_steps = []
        for t in range(horizon):
            surv_steps.append(cur)
            cur = cur * one_minus[t]
        survival_at_step = torch.stack(surv_steps, 0)
        survival = cur
    else:
        alive = torch.cumprod(1.0 - termination, 0)
        survival_at_step = torch.cat((torch.ones(1, batch, device=device), alive[:-1]), 0)
        survival = alive[-1]
    discount = gamma ** torch.arange(horizon, device=device, dtype=torch.float32).unsqueeze(-1)
    imagined_return = (discount * survival_at_step * rewards).sum(0)
    return DiscountedRewards(rewards, termination, survival_at_step, survival, imagined_return)


def prepend_seed_states(state0, states):
    return tuple(
        torch.cat(
            (
                state0[i].unsqueeze(0),
                torch.stack([item[i].detach() for item in states]),
            ),
            0,
        )
        for i in range(6)
    )


def critic_recovery_context(seed, state0, bodies, horizon, batch, device, kinematics, recovery_cfg, timing):
    state_ages = seed["ep_step"][None] + torch.arange(horizon + 1, device=device)[:, None]
    remaining = remaining_protection(
        seed["recovery_role"][None],
        state_ages,
        recovery_cfg=recovery_cfg,
        timing=timing,
    )
    seed_bodies = kinematics.forward(*state0)
    critic_bodies = tuple(
        torch.cat(
            (
                start[None],
                future.detach().reshape(horizon, batch, *future.shape[1:]),
            ),
            0,
        ).flatten(0, 1)
        for start, future in zip(seed_bodies, bodies, strict=True)
    )
    return {
        "remaining": remaining.flatten(),
        "body_state": critic_bodies,
    }


def recovery_contexts(seed, states_flat, horizon, batch, device, kinematics, recovery_cfg, timing):
    bodies = kinematics.forward(*states_flat)
    body_context = {"body_state": bodies}
    ages = seed["ep_step"][None] + torch.arange(horizon, device=device)[:, None]
    roles = seed["recovery_role"][None].expand_as(ages)
    clock_context = {
        "recovery_role": roles.flatten(),
        "ep_step": ages.flatten(),
    }
    tail_remaining = remaining_protection(
        seed["recovery_role"],
        seed["ep_step"] + horizon,
        recovery_cfg=recovery_cfg,
        timing=timing,
    )
    tail_context = {
        "remaining": tail_remaining,
        "body_state": tuple(value.reshape(horizon, batch, *value.shape[1:])[-1] for value in bodies),
    }
    return bodies, body_context, clock_context, tail_context


def critic_loss(prediction, targets, valid, weights, horizon):
    # Paper Eq. (3): time SUM / batch MEAN. The reference code
    # instead takes a time-and-batch mean (a factor H smaller).
    squared_error = (prediction - targets).square()
    return (
        horizon
        * torch.where(
            valid,
            squared_error * weights,
            0.0,
        ).mean()
    )


def score_transitions(
    trajectory,
    seed,
    rollout_reference,
    mdp,
    horizon,
    batch,
    device,
    recovery_enabled,
    *,
    reward_fn=None,
    soft_term_fn=None,
):
    bodies = None
    states = trajectory.states
    actions, previous_actions = trajectory.actions, trajectory.previous_actions

    def flat(values):
        return torch.stack(values).flatten(0, 1)

    states_flat = tuple(flat([item[i] for item in states]) for i in range(6))
    actions_flat = flat(actions)
    previous_flat = flat(previous_actions)
    body_context, clock_context, tail_context = {}, {}, {}
    if recovery_enabled:
        # Share the post-state FK across reward, hazard and both
        # critic paths. The WM never predicts an episode clock.
        bodies, body_context, clock_context, tail_context = recovery_contexts(
            seed,
            states_flat,
            horizon,
            batch,
            device,
            mdp.kin,
            mdp.mdp_cfg.recovery,
            mdp.timing,
        )
    rewards = (mdp.reward if reward_fn is None else reward_fn)(
        states_flat,
        rollout_reference,
        actions_flat,
        previous_flat,
        **body_context,
    ).view(horizon, batch)
    termination = (mdp.soft_termination if soft_term_fn is None else soft_term_fn)(
        states_flat, rollout_reference, **body_context, **clock_context
    ).view(horizon, batch)
    return rewards, termination, bodies, tail_context


def world_window_loss(losses, batch):
    """Eq. 1 sums feature errors across time and averages over sampled windows."""
    return torch.stack(losses).sum() / batch
