"""Structured learning configuration with a lossless legacy adapter."""

from supermimic.learning.config.algorithm import OptimCfg, ReplayCfg, SuperMimicAlgCfg
from supermimic.learning.config.legacy import TrainingConfig
from supermimic.learning.config.networks import ActorCfg, CriticCfg, WorldModelCfg
from supermimic.learning.config.runner import RunnerCfg

__all__ = [
    "TrainingConfig",
    "ActorCfg",
    "CriticCfg",
    "WorldModelCfg",
    "OptimCfg",
    "ReplayCfg",
    "SuperMimicAlgCfg",
    "RunnerCfg",
]
