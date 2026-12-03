"""Phase 5 contracts for structured configuration and legacy ABI."""


def test_structured_config_exports_and_legacy_round_trip():
    from mimic_baseline.tasks.supermimic.learning.config import (
        ActorCfg,
        RunnerCfg,
        TrainingConfig,
    )

    legacy = TrainingConfig(robot_name="g1", hist=2, goal_frames=3, recovery_enabled=True)
    restored = TrainingConfig(**legacy.as_dict())
    assert restored.as_dict() == legacy.as_dict()
    assert RunnerCfg().actor == ActorCfg()


def test_legacy_config_is_a_compatibility_adapter_not_the_structured_owner():
    import importlib

    config = importlib.import_module(
        "mimic_baseline.tasks.supermimic.learning.config"
    )
    legacy = importlib.import_module(
        "mimic_baseline.tasks.supermimic.learning.config.legacy"
    )
    assert config.TrainingConfig is legacy.TrainingConfig
    assert config.RunnerCfg.__module__.endswith("config.runner")
