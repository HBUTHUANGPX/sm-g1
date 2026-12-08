"""Top-level structured runner settings."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace

from supermimic.learning.config.algorithm import ReplayCfg, SuperMimicAlgCfg
from supermimic.learning.config.networks import ActorCfg, CriticCfg, WorldModelCfg


@dataclass
class RunnerCfg:
    seed: int = 0
    device: str = "cuda:0"
    iterations: int = 320_000
    save_every: int = 2000
    log_every: int = 50
    eval_every: int = 4000
    log_dir: str = ""
    wm_only_iters: int = 0
    cuda_cache_clear_interval: int = 20
    actor: ActorCfg = field(default_factory=ActorCfg)
    critic: CriticCfg = field(default_factory=CriticCfg)
    world_model: WorldModelCfg = field(default_factory=WorldModelCfg)
    algorithm: SuperMimicAlgCfg = field(default_factory=SuperMimicAlgCfg)
    replay: ReplayCfg = field(default_factory=ReplayCfg)

    _original: dict | None = field(default=None, init=False, repr=False, compare=False)


def config_group(runner, group):
    if group == "optim":
        return runner.algorithm.optim
    return getattr(runner, group) if group else runner


def replace_config_group(runner, group, changes):
    if group == "optim":
        runner.algorithm = replace(runner.algorithm, optim=replace(runner.algorithm.optim, **changes))
    elif group:
        setattr(runner, group, replace(config_group(runner, group), **changes))
    else:
        for name, value in changes.items():
            setattr(runner, name, value)


def _validate_field(key, value, default, path):
    name = f"{path}.{key}"
    if isinstance(default, tuple):
        if type(value) is not tuple or not value:
            raise ValueError(f"Invalid {name}")
        if key == "hidden_dims":
            valid = all(type(width) is int and width > 0 for width in value)
        else:
            valid = len(value) == 2 and all(type(beta) in (float, int) and 0 <= beta < 1 for beta in value)
        if not valid:
            raise ValueError(f"Invalid {name}")
    elif type(default) is float:
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError(f"Invalid {name}")
    elif type(value) is not type(default):
        raise ValueError(f"Invalid {name}")
    elif is_dataclass(default):
        for item in fields(default):
            if item.init:
                _validate_field(item.name, getattr(value, item.name), getattr(default, item.name), name)


def update_learning(cfg, groups):
    """Apply typed native fields and reject ambiguous values before allocating models."""

    actor = groups.get("actor", {})
    algorithm = groups.get("algorithm", {})
    if (
        isinstance(actor, Mapping)
        and isinstance(algorithm, Mapping)
        and "use_relative_orientation" in actor
        and "actor_relative_orientation" in algorithm
    ):
        raise ValueError("Duplicate actor orientation settings")
    if isinstance(algorithm, Mapping) and "actor_relative_orientation" in algorithm:
        if not isinstance(actor, Mapping):
            raise ValueError("Expected fields in actor")
        groups = {
            **groups,
            "actor": {**actor, "use_relative_orientation": algorithm["actor_relative_orientation"]},
            "algorithm": {k: v for k, v in algorithm.items() if k != "actor_relative_orientation"},
        }
    for group, values in groups.items():
        if group not in (
            "actor",
            "critic",
            "world_model",
            "optim",
            "algorithm",
            "replay",
        ):
            raise ValueError(f"Unknown learning group {group}")
        owner = config_group(cfg, group)
        if not isinstance(values, Mapping):
            raise ValueError(f"Expected fields in {group}")
        allowed = {item.name for item in fields(owner)} - {"optim"}
        changes = {}
        for key, value in values.items():
            if key not in allowed:
                raise ValueError(f"Unknown field {group}.{key}")
            default = getattr(type(owner)(), key)
            if isinstance(default, tuple) and isinstance(value, list):
                value = tuple(value)
            _validate_field(key, value, default, group)
            changes[key] = value
        replace_config_group(cfg, group, changes)


def validate_learning(cfg):

    _validate_field("runner", cfg, RunnerCfg(), "learning")
    a, o = cfg.algorithm, cfg.algorithm.optim
    positive = (
        cfg.iterations,
        cfg.save_every,
        cfg.log_every,
        a.hist,
        a.goal_frames,
        a.num_envs,
        a.horizon,
        a.wm_window,
        a.wm_batches,
        a.wm_batch_size,
        a.policy_batch_size,
        a.critic_epochs,
        a.critic_minibatches,
        o.lr_decay_iters,
        cfg.replay.warmup_steps,
        cfg.replay.buffer_steps,
        cfg.actor.z_dim,
    )
    if any(type(x) is not int or x <= 0 for x in positive):
        raise ValueError("Learning counts must be positive integers")
    if any(type(x) is not int or x < 0 for x in (cfg.wm_only_iters, cfg.eval_every, cfg.cuda_cache_clear_interval)):
        raise ValueError("Runner intervals must be non-negative integers")
    if cfg.replay.buffer_steps < a.wm_window:
        raise ValueError("Replay capacity must cover world-model window")
    if not (0 < a.utd <= 1 and 0 <= a.gamma < 1 and 0 <= a.gae_lambda <= 1 and 0 <= o.lr_floor <= 1):
        raise ValueError("Invalid learning discount, update ratio or LR floor")
    if any(
        not math.isfinite(v) or v <= 0
        for v in (
            o.lr,
            o.lr_scale,
            o.max_grad_norm,
            o.actor_grad_value_clip,
            cfg.world_model.out_norm_eps,
            cfg.actor.action_limit,
        )
    ):
        raise ValueError("Invalid learning scale or clip")
    if (
        not math.isfinite(cfg.actor.output_weight_scale)
        or cfg.actor.output_weight_scale < 0
        or not math.isfinite(a.action_noise_std)
        or a.action_noise_std < 0
    ):
        raise ValueError("Invalid actor output scale or action noise")
    if any(n.activation not in ("elu", "silu", "relu", "tanh") for n in (cfg.actor, cfg.critic, cfg.world_model)):
        raise ValueError("Unsupported network activation")
    if (
        a.goal_mode not in ("reference", "state_relative")
        or cfg.world_model.target_mode not in ("residual", "increment", "semi_implicit")
        or cfg.world_model.rotation_mode not in ("6d", "so3")
        or a.actor_recompute not in ("none", "policy", "full")
        or a.optim.grad_check not in ("strict", "device", "off")
        or a.optim.actor_opt not in ("adam", "muon")
        or a.optim.world_model_opt not in ("adam", "muon")
    ):
        raise ValueError("Unsupported learning mode")
    if not math.isfinite(a.policy_ema) or not (0.0 <= a.policy_ema < 1.0):
        raise ValueError("policy_ema must be in [0, 1)")
    if not math.isfinite(a.wm_mirror) or not (0.0 <= a.wm_mirror <= 1.0):
        raise ValueError("wm_mirror must be in [0, 1]")
    if not math.isfinite(o.pi_lr_mult) or o.pi_lr_mult <= 0:
        raise ValueError("pi_lr_mult must be positive")
    if not math.isfinite(o.lr_decay_ret) or o.lr_decay_ret < 0:
        raise ValueError("lr_decay_ret must be non-negative")
    if o.lr_decay_len <= 0 or o.lr_decay_by < 0:
        raise ValueError("Invalid lr_decay schedule")
    if not math.isfinite(o.cot_clip) or o.cot_clip < 0:
        raise ValueError("cot_clip must be non-negative")
