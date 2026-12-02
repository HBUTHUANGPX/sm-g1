"""Original ManagerBased SuperMimic with G1 proprioceptive tracking.

G1 flat, recovery and evaluation tasks use the original environment and Trainer.
The RX-P2 flat task and env_managed import remain for compatibility. The incomplete
ERP environment is not distributed; see docs/supported-scope.md.
"""

import gymnasium as gym

_ENTRY = "mimic_baseline.tasks.supermimic.envs.manager_based"
_CFG = "mimic_baseline.tasks.supermimic.envs.configs.base"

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
    kwargs={"env_cfg_entry_point": "mimic_baseline.tasks.supermimic.envs.configs.g1:G1SuperMimicEnvCfg"},
)


gym.register(
    id="SuperMimic-Recovery-G1-v0",
    entry_point=f"{_ENTRY}:SuperMimicRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "mimic_baseline.tasks.supermimic.envs.configs.g1:G1RecoveryEnvCfg"},
)


gym.register(
    id="SuperMimic-Evaluation-G1-v0",
    entry_point="mimic_baseline.tasks.supermimic.envs.evaluation:G1EvaluationEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "mimic_baseline.tasks.supermimic.envs.evaluation:G1EvaluationEnvCfg"},
)
