"""Canonical owners replace historical forwarding and split report modules."""

import importlib
from pathlib import Path


def test_reports_and_progress_have_one_owner():
    from supermimic.evaluation.reporting import build_report, write_clean_results, write_results
    from supermimic.evaluation.rollout import RolloutProgress

    assert all(f.__module__ == "supermimic.evaluation.reporting" for f in (build_report, write_clean_results, write_results))
    assert RolloutProgress.__module__ == "supermimic.evaluation.rollout"


def test_retired_forwarders_and_fragmented_modules_are_absent():
    package = Path(importlib.import_module("supermimic").__file__).parent
    for name in (
        "env_managed.py", "envs/configs/g1.py", "evaluation/joint_delay.py",
        "evaluation/report.py", "evaluation/clean_reporting.py", "evaluation/progress.py",
        "evaluation/constants.py", "core/action_bounds.py", "learning/utils/tensor.py",
        "envs/mdp/events.py", "envs/mdp/curriculum.py", "validation",
    ):
        assert not (package / name).exists(), name


def test_g1_gym_factory_keeps_explicit_resources(monkeypatch):
    import sys
    from types import SimpleNamespace

    from supermimic.robots.g1.asset import flat_env_cfg, recovery_env_cfg

    monkeypatch.setitem(sys.modules, "supermimic.envs.configs.tracking",
                        SimpleNamespace(TrackingEnvCfg=lambda **kw: SimpleNamespace(**kw)))
    for factory, delayed in ((flat_env_cfg, False), (recovery_env_cfg, True)):
        cfg = factory(robot_urdf="robot.urdf", robot_usd="robot.usd", backend="newton")
        assert cfg.robot_urdf == "robot.urdf" and cfg.robot_usd == "robot.usd"
        assert cfg.robot_name == "g1" and cfg.action_dim == 29
        assert cfg.actuator_type == ("delayed_pd" if delayed else "implicit")
        assert cfg.max_delay == (4 if delayed else 0)
