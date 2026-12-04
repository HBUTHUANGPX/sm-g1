"""Top-level structured runner settings."""
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from .algorithm import ReplayCfg, SuperMimicAlgCfg
from .networks import ActorCfg, CriticCfg, WorldModelCfg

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

    @classmethod
    def from_legacy_config(cls, cfg, *, small_model=False):
        """Decode known fields while retaining the exact historical wire record."""
        original = cfg if isinstance(cfg, Mapping) else vars(cfg)
        result = cls()
        for group, bindings in _bindings(result):
            changes = {name: original[key] for name, key in bindings.items() if key in original}
            _replace_group(result, group, changes)
        if small_model:
            result.actor = replace(result.actor, hidden_dims=(64, 64))
            result.world_model = replace(result.world_model, hidden_dims=(64, 64))
        result._original = deepcopy(dict(original))
        return result

    def to_legacy_dict(self):
        from .legacy import TrainingConfig
        result = deepcopy(self._original) if self._original is not None else TrainingConfig().as_dict()
        for group, bindings in _bindings(self):
            owner = _owner(self, group)
            for name, key in bindings.items():
                value = getattr(owner, name)
                if key in result and result[key] != value:
                    result[key] = deepcopy(value)
        return result


def _owner(runner, group):
    if group == "optim":
        return runner.algorithm.optim
    return getattr(runner, group) if group else runner


def _replace_group(runner, group, changes):
    if group == "optim":
        runner.algorithm = replace(runner.algorithm, optim=replace(runner.algorithm.optim, **changes))
    elif group:
        setattr(runner, group, replace(_owner(runner, group), **changes))
    else:
        for name, value in changes.items():
            setattr(runner, name, value)


def _bindings(runner):
    from .legacy import TrainingConfig
    flat = {item.name for item in fields(TrainingConfig)}
    aliases = {"wm_batch_size": "wm_batch", "policy_batch_size": "policy_batch",
               "action_noise_std": "action_noise", "target_mode": "wm_target_mode",
               "use_relative_orientation": "actor_relative_orientation"}
    for group in ("", "algorithm", "replay", "optim", "actor", "world_model"):
        names = (item.name for item in fields(_owner(runner, group)))
        yield group, {name: aliases.get(name, name) for name in names if aliases.get(name, name) in flat}


__all__ = ["RunnerCfg"]
