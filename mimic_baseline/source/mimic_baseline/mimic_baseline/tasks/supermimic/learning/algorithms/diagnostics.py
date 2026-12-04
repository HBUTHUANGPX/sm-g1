"""Stateless metric reductions for collection, imagination and model fitting."""
import torch


def collection_metrics(executed, state0, reference, max_step_reward, mean_tensor):
    yield (
        {
            "Train/reward": mean_tensor(executed["r"]) / max_step_reward,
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
        }, {}
    )
    for field, metric in (("ep_len", "Train/episode_length"), ("ep_ret_norm", "Train/reward_fraction_actual_length")):
        if field in executed:
            value = executed[field]
            yield {metric: value}, {"sample_counts": {metric: value.numel()}}
    if "terms" in executed:
        for name, value in executed["terms"].items():
            yield {f"Reward/{name}": value}, {}
        for name in (
            "e_body_pos",
            "e_body_ori",
            "e_root_pos",
            "action_rate",
            "joint_limit",
        ):
            if name in executed["terms"]:
                yield (
                    {f"Tracking/{name}": executed["terms"][name]}, {}
                )


def actor_metrics(trajectory, outcome, actor_loss, actor_grad, replay_weight, max_step_reward, gamma, bound_bootstrap):
    horizon, batch = outcome.rewards.shape
    final_critic = outcome.tail_value
    reward_sum = (outcome.survival_at_step * outcome.rewards).detach().sum(0)
    tail_over_bound = (
        (
            (
                final_critic.detach()
                > max_step_reward / (1.0 - gamma)
            )
            & torch.isfinite(final_critic.detach())
        )
        .float()
        .mean()
    )
    actor_metrics = {
        "Loss/actor": actor_loss.detach(),
        "Gradient/actor": actor_grad.detach(),
        "Tracking/imagined_return": (reward_sum / horizon / max_step_reward)
        .mean()
        .detach(),
        "Tracking/imagined_survival": outcome.survival.mean().detach(),
        "Actor/reward_return": (outcome.discounted_reward * replay_weight)
        .mean()
        .detach(),
        "Actor/bootstrap_return": (outcome.bootstrap * replay_weight)
        .mean()
        .detach(),
        "Critic/raw_tail_value_max_mean": final_critic.detach().amax(),
        "Critic/raw_tail_over_bound_fraction": tail_over_bound,
        "Critic/bootstrap_bound_fraction": (
            tail_over_bound
            if bound_bootstrap
            else final_critic.new_zeros(())
        ),
        "Imagination/action_clip_fraction": (
            torch.stack(trajectory.clip_counts).sum()
            / (horizon * batch * trajectory.actions[0].shape[-1])
        ),
        "Imagination/raw_action_abs_max_mean": torch.stack(
            trajectory.action_maxima
        ).amax(),
    }
    return actor_metrics


def world_model_metrics(rollout, mask, window, loss, grad_norm):
    physical_errors = rollout["physical_errors"]
    normalized_errors = rollout["normalized_errors"]
    first_mask, last_mask = mask[:, 0], mask[:, -1]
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
        f"Model/physical_rmse_{window}": rmse_last.detach(),
        "Model/running_std_normalized_rmse_1": normalized_1.detach(),
        f"Model/running_std_normalized_rmse_{window}": normalized_last.detach(),
        "Gradient/world_model": grad_norm.detach(),
        "Model/mean_running_std_normalized_window_error": (
            torch.stack(normalized_errors).sum()
            / mask.sum().clamp_min(1)
        ).detach(),
        "Model/mean_physical_mse": (
            torch.stack(physical_errors).sum()
            / mask.sum().clamp_min(1)
        ).detach(),
    }


def horizon_errors(error, std, mask, layout, step_horizon, horizons):
    metrics = {}
    normalized = (error[..., :layout.state_dim] / std[..., :layout.state_dim]).square()
    denominator = mask.sum().clamp_min(1)
    for horizon in horizons:
        if step_horizon == horizon:
            metrics[f"Model/physical_rmse_{horizon}"] = torch.sqrt(
                (error[..., :layout.state_dim].square().mean(-1) * mask).sum()
                / denominator
            )
            metrics[f"Model/running_std_normalized_rmse_{horizon}"] = (
                torch.sqrt((normalized.mean(-1) * mask).sum() / denominator)
            )
    if step_horizon in horizons:
        groups = {
            "root_pos": slice(0, 3),
            "root_rot": slice(3, 9),
            "root_linvel": slice(9, 12),
            "root_angvel": slice(12, 15),
            "joint_pos": layout.joint_pos,
            "joint_vel": layout.joint_vel,
        }
        for name, group in groups.items():
            metrics[f"Model/physical_{name}_rmse_{step_horizon}"] = torch.sqrt(
                (error[..., group].square().mean(-1) * mask).sum()
                / denominator
            )
            metrics[
                f"Model/running_std_normalized_{name}_rmse_{step_horizon}"
            ] = torch.sqrt(
                (normalized[..., group].mean(-1) * mask).sum() / denominator
            )
    return metrics


def count_metrics(transitions, global_transitions, windows, global_windows, optimizer_steps, sim_steps, global_sim_steps):
    return {
        "Counts/transitions": float(transitions),
        "Counts/transitions_local": float(transitions),
        "Counts/transitions_global": float(global_transitions),
        "Counts/windows_local": float(windows),
        "Counts/windows_global": float(global_windows),
        "Counts/optimizersteps": float(optimizer_steps),
        "Counts/sim_steps_local": float(sim_steps),
        "Counts/sim_steps_global": float(global_sim_steps),
    }


def training_metrics(cfg, world_size, current_lr, iteration, wm_only_iters, action_limit, max_step_reward):
    return {
        "Training/world_size": float(world_size),
        "Training/envs_local": float(cfg.num_envs),
        "Training/envs_global": float(cfg.num_envs * world_size),
        "Training/wm_batch_local": float(cfg.wm_batch_size),
        "Training/wm_batch_global": float(cfg.wm_batch_size * world_size),
        "Training/wm_batches_per_iteration_local": float(cfg.wm_batches),
        "Training/wm_batches_per_iteration_global": float(
            cfg.wm_batches * world_size
        ),
        "Training/policy_batch_local": float(cfg.policy_batch_size),
        "Training/policy_batch_global": float(
            cfg.policy_batch_size * world_size
        ),
        "Training/lr_base": float(cfg.optim.lr),
        "Training/lr_scale": float(cfg.optim.lr_scale),
        "Training/lr_effective": float(current_lr),
        "Training/utd_per_vector_step": float(cfg.utd),
        "Training/wm_only_iters": float(wm_only_iters),
        "Training/policy_updates_enabled": float(
            iteration > wm_only_iters
        ),
        "Training/collection_action_limit": action_limit,
        "Training/bound_bootstrap_value": float(cfg.bound_bootstrap_value),
        "Training/bootstrap_upper_bound": max_step_reward
        / (1.0 - cfg.gamma),
    }


def collection_action_metrics(noisy_action, action_limit):
    return {
        "Collection/action_clip_fraction": (noisy_action.abs() > action_limit).float().mean(),
        "Collection/raw_action_abs_max_mean": noisy_action.abs().amax(),
    }


def step_errors(error, std, width, mask):
    normalized = (error[..., :width] / std[..., :width]) ** 2
    # Local raw-state SSE choice. Eq. (1) leaves state scaling unspecified;
    # the reference implementation instead uses inverse-variance weights.
    loss = (error[..., :width].square().sum(-1) * mask).sum()
    normalized_sum = (normalized.mean(-1) * mask).sum()
    physical_sum = (error[..., :width].square().mean(-1) * mask).sum()
    return loss, normalized_sum, physical_sum
