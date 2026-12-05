from dataclasses import replace

import pytest

from supermimic.contracts.execution import robot_contract, validate_robot_contract
from supermimic.contracts.layouts import TaskLayout
from supermimic.robots.registry import get_robot
from supermimic.runtime.configuration import restore_run_config
from tests.helpers.checkpoint_fixtures import HistoricalConfig as TrainingConfig


def fixture():
    spec = get_robot("synthetic").specification()
    return spec, TaskLayout(5, spec.action_indices, len(spec.tracked_body_names))


def test_new_jobs_enable_velocity_limits_but_old_restore_does_not():
    cfg = TrainingConfig(robot_name="g1")
    assert getattr(cfg, "newton_velocity_limits", False) is True
    old = cfg.as_dict()
    old.pop("newton_velocity_limits")
    ck = {"format": "supermimic-g1-v1", "config": old, "provenance": {"backend": "newton"}}
    restored, _ = restore_run_config(ck, {})
    assert restored["newton_velocity_limits"] is False
    with pytest.raises(ValueError, match="preserves"):
        restore_run_config(ck, {"newton_velocity_limits": True})


def test_full_resume_rejects_changed_policy_but_weight_initialization_is_explicit():
    spec, layout = fixture()
    cfg = TrainingConfig(robot_name="synthetic")
    assert hasattr(cfg, "newton_velocity_limits")
    legacy = replace(cfg, newton_velocity_limits=False)
    ck = {"robot_contract": robot_contract(spec, layout, config=legacy)}
    with pytest.raises(ValueError, match="contract"):
        validate_robot_contract(ck, spec, layout, config=cfg)
    validate_robot_contract(ck, spec, layout, config=cfg, weights_only=True)
    with pytest.raises(ValueError, match="contract"):
        validate_robot_contract(ck, spec, layout, config=replace(cfg, hist=cfg.hist + 1), weights_only=True)


def test_missing_execution_contract_cannot_silently_enable_new_physics():
    spec, layout = fixture()
    ck = {"robot_contract": robot_contract(spec, layout)}
    with pytest.raises(ValueError, match="velocity"):
        validate_robot_contract(ck, spec, layout, config=TrainingConfig(robot_name="synthetic"))


def test_sectioned_configuration_accepts_explicit_boolean_policy(tmp_path):
    p = tmp_path / "task.json"
    p.write_text('{"execution":{"newton_velocity_limits":false}}')
    from supermimic.cli.train import parse_arguments

    assert parse_arguments(["--config", str(p), "--data-root", ".", "--log-dir", "."]).newton_velocity_limits is False


def test_effective_asset_limits_are_bound_for_resume_but_not_weights():
    spec, layout = fixture()
    cfg = TrainingConfig(robot_name="synthetic")
    control = {"newton_velocity_limits": {"version": 1, "joint_limits": [1.0, 2.0, 3.0, 4.0, 5.0]}}
    changed = {"newton_velocity_limits": {"version": 1, "joint_limits": [1.0, 2.0, 3.0, 4.0, 6.0]}}
    ck = {"robot_contract": robot_contract(spec, layout, config=cfg, control=control)}
    with pytest.raises(ValueError, match="Control contract"):
        validate_robot_contract(ck, spec, layout, config=cfg, control=changed)
    validate_robot_contract(ck, spec, layout, config=cfg, control=changed, weights_only=True)
