"""Public learning API; optional models and the simulator load on demand."""

from importlib import import_module

_EXPORTS = {
    "ActorCfg": ".config",
    "CriticCfg": ".config",
    "WorldModelCfg": ".config",
    "OptimCfg": ".config",
    "SuperMimicAlgCfg": ".config",
    "RunnerCfg": ".config",
    "ReplayCfg": ".config",
    "RunningNorm": ".networks.normalization",
    "Policy": ".modules.policy",
    "Critic": ".modules.critic",
    "WorldModel": ".modules.world_model",
    "DepthPolicy": ".modules.perception.modules",
    "HeightCritic": ".modules.perception.modules",
    "RecurrentWorldModel": ".modules.perception.modules",
    "ReplayBuffer": ".storage",
    "SuperMimicAlgorithm": ".algorithms.supermimic",
    "ModelBasedRunner": ".runners.model_based_runner",
    "TrainingLogger": ".utils.logger",
    "Checkpointer": ".utils.checkpoint",
    "Trainer": ".trainer",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
