"""Structured learning configuration with a lossless legacy adapter."""
from .legacy import TrainingConfig
from .networks import ActorCfg, CriticCfg, WorldModelCfg
from .algorithm import OptimCfg, ReplayCfg, SuperMimicAlgCfg
from .runner import RunnerCfg

__all__ = [
    "TrainingConfig", "ActorCfg", "CriticCfg", "WorldModelCfg", "OptimCfg",
    "ReplayCfg", "SuperMimicAlgCfg", "RunnerCfg",
]
