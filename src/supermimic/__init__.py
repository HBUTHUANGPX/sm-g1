"""Parameterized ManagerBased motion tracking for registered robot presets."""

import gymnasium as gym

gym.register(
    id="SuperMimic-Tracking-v0",
    entry_point="supermimic.envs.configs.tracking:make_tracking_env",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "supermimic.envs.configs.tracking:TrackingEnvCfg"},
)
