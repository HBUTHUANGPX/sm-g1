"""Historical flat records and the versioned learning checkpoint extension."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import fields, replace

from supermimic.learning.config.runner import (
    RunnerCfg,
    _owner,
    _replace_group,
    update_learning,
    validate_learning,
)


def historical_settings(record):
    """Expand a saved flat record without modifying its sparse wire representation."""
    from supermimic.learning.config.legacy import TrainingConfig

    defaults = TrainingConfig().as_dict()
    defaults.update(actor_relative_orientation=False, newton_velocity_limits=False)
    if record.get("perception", False):
        defaults["perception_arch"] = "latent"
    return {**defaults, **record}


def decode_legacy(cfg, *, small_model=False):
    original = cfg if isinstance(cfg, Mapping) else vars(cfg)
    effective = historical_settings(original) if isinstance(cfg, Mapping) else original
    result = RunnerCfg()
    for group, bindings in legacy_bindings(result):
        changes = {name: effective[key] for name, key in bindings.items() if key in effective}
        _replace_group(result, group, changes)
    if small_model:
        result.actor = replace(result.actor, hidden_dims=(64, 64))
        result.world_model = replace(result.world_model, hidden_dims=(64, 64))
    result._original = deepcopy(dict(original))
    return result


def encode_legacy(runner):
    from supermimic.learning.config.legacy import TrainingConfig

    result = deepcopy(runner._original) if runner._original is not None else TrainingConfig().as_dict()
    defaults = RunnerCfg()
    for group, bindings in legacy_bindings(runner):
        owner = _owner(runner, group)
        for name, key in bindings.items():
            value = getattr(owner, name)
            # Explicit runner schedule/location changes must survive even a sparse record.
            added = not group and key not in result and value != getattr(defaults, name)
            if added or (key in result and result[key] != value):
                result[key] = deepcopy(value)
    return result


def legacy_bindings(runner):
    from supermimic.learning.config.legacy import TrainingConfig

    flat = {item.name for item in fields(TrainingConfig)}
    aliases = {
        "wm_batch_size": "wm_batch",
        "policy_batch_size": "policy_batch",
        "action_noise_std": "action_noise",
        "target_mode": "wm_target_mode",
        "use_relative_orientation": "actor_relative_orientation",
    }
    for group in ("", "algorithm", "replay", "optim", "actor", "world_model"):
        names = (item.name for item in fields(_owner(runner, group)))
        yield (
            group,
            {name: aliases.get(name, name) for name in names if aliases.get(name, name) in flat},
        )


def learning_extension(cfg, record, small_model):
    """Only encode learning fields the historical schema cannot reconstruct."""
    baseline = RunnerCfg.from_legacy_config(record, small_model=small_model)
    result = {}
    for group in ("actor", "critic", "world_model", "optim", "replay", "algorithm"):
        owner = _owner(cfg, group)
        defaults = _owner(baseline, group)
        changed = {
            f.name: getattr(owner, f.name)
            for f in fields(owner)
            if f.name != "optim" and getattr(owner, f.name) != getattr(defaults, f.name)
        }
        if changed:
            result[group] = changed
    return {"version": 1, **result} if result else {}


def saved_learning(snapshot, *, device=None):
    config = snapshot["config"]
    cfg = RunnerCfg.from_legacy_config(config, small_model=snapshot.get("provenance", {}).get("small_model", False))
    extension = snapshot.get("learning", {})
    if not isinstance(extension, Mapping):
        raise ValueError("Invalid learning extension")
    if extension:
        if "version" in extension:
            if type(extension["version"]) is not int or extension["version"] != 1:
                raise ValueError("Unsupported learning extension version")
            groups = {k: v for k, v in extension.items() if k != "version"}
            mapped = dict(legacy_bindings(cfg))
            # Early writers also stored the actor setting under the algorithm group.
            mapped["algorithm"]["actor_relative_orientation"] = "actor_relative_orientation"
            for group, values in groups.items():
                if group not in (
                    "actor",
                    "critic",
                    "world_model",
                    "optim",
                    "replay",
                    "algorithm",
                ) or not isinstance(values, Mapping):
                    raise ValueError(f"Invalid saved learning group {group}")
                for name, key in mapped.get(group, {}).items():
                    if name in values and key in config and values[name] != config[key]:
                        raise ValueError(f"Conflicting saved learning field {key}")
        elif (
            set(extension) == {"actor"}
            and isinstance(extension["actor"], Mapping)
            and set(extension["actor"]) == {"action_limit"}
        ):
            groups = extension
        else:
            raise ValueError("Unknown unversioned learning extension")
        # Early version-one writers could emit both aliases for sparse records.
        actor = groups.get("actor", {})
        algorithm = groups.get("algorithm", {})
        if (
            "use_relative_orientation" in actor
            and "actor_relative_orientation" in algorithm
            and actor["use_relative_orientation"] is algorithm["actor_relative_orientation"]
        ):
            groups = {**groups, "algorithm": {k: v for k, v in algorithm.items() if k != "actor_relative_orientation"}}
        update_learning(cfg, groups)
    if device is not None:
        cfg.device = device
    validate_learning(cfg)
    return cfg
