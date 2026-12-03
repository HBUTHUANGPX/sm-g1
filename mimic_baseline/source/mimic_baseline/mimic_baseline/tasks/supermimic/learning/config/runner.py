"""Top-level structured runner settings."""
from dataclasses import dataclass, field
from .algorithm import ReplayCfg, SuperMimicAlgCfg
from .networks import ActorCfg, CriticCfg, WorldModelCfg

@dataclass
class RunnerCfg:
    seed: int = 0
    device: str = "cuda:0"
    iterations: int = 320_000
    save_every: int = 2000
    log_every: int = 50
    actor: ActorCfg = field(default_factory=ActorCfg)
    critic: CriticCfg = field(default_factory=CriticCfg)
    world_model: WorldModelCfg = field(default_factory=WorldModelCfg)
    algorithm: SuperMimicAlgCfg = field(default_factory=SuperMimicAlgCfg)
    replay: ReplayCfg = field(default_factory=ReplayCfg)

__all__ = ["RunnerCfg"]
