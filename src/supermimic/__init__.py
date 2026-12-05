"""Original ManagerBased SuperMimic with G1 proprioceptive tracking.

G1 flat, recovery and evaluation tasks use the original environment and Trainer.
The RX-P2 flat task remains registered. The incomplete
ERP environment is not distributed; see docs/supported-scope.md.
"""

import gymnasium as gym

_ENTRY = "supermimic.envs.manager_based"
_CFG = "supermimic.envs.configs.base"

gym.register(
    id="SuperMimic-Flat-RXP2-v0",
    entry_point=f"{_ENTRY}:SuperMimicRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{_CFG}:SuperMimicEnvCfg",
    },
)

# G1 uses the same ManagerBased environment and model-based Trainer.
gym.register(
    id="SuperMimic-Flat-G1-v0",
    entry_point=f"{_ENTRY}:SuperMimicRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "supermimic.robots.g1.asset:flat_env_cfg"},
)


gym.register(
    id="SuperMimic-Recovery-G1-v0",
    entry_point=f"{_ENTRY}:SuperMimicRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "supermimic.robots.g1.asset:recovery_env_cfg"},
)


gym.register(
    id="SuperMimic-Evaluation-G1-v0",
    entry_point="supermimic.envs.evaluation:TrackingEvaluationEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "supermimic.robots.g1.asset:evaluation_env_cfg"},
)
