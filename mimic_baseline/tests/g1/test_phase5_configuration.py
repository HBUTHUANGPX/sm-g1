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


def test_sparse_legacy_record_is_detached_and_preserves_unknown_fields():
    from mimic_baseline.tasks.supermimic.learning.config import RunnerCfg
    source = {"extra": {"x": [1, 2]}, "wm_batch": 31, "hist": 7}
    runner = RunnerCfg.from_legacy_config(source, small_model=True)
    assert runner.algorithm.wm_batch_size == 31
    assert runner.critic.hidden_dims == (256, 128)
    assert runner.actor.hidden_dims == runner.world_model.hidden_dims == (64, 64)
    assert list(runner.to_legacy_dict().items()) == list(source.items())
    source["extra"]["x"].append(3)
    assert runner.to_legacy_dict()["extra"] == {"x": [1, 2]}
