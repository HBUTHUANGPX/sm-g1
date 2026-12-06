"""Configuration contract; Isaac Lab runtime parity lives in native validation."""

import copy
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def grouped_module(monkeypatch):
    # Only unavailable simulator imports are stubbed. Configuration conversion is real.
    package = "_grouped_contract.envs"
    root = ModuleType(package)
    root.__path__ = []
    monkeypatch.setitem(sys.modules, package, root)
    native = ModuleType("isaaclab.actuators")
    native.IdealPDActuator = type("IdealPDActuator", (), {})
    monkeypatch.setitem(sys.modules, "isaaclab.actuators", native)
    actuators = ModuleType(package + ".actuators")
    actuators.DelayedPDActuator = type("DelayedPDActuator", (), {"checkpoint_identity": "delayed-pd"})
    monkeypatch.setitem(sys.modules, "supermimic.envs.actuators.delayed_pd", actuators)
    path = Path(__file__).parents[2] / "src/supermimic/envs/actuators/grouped_actuators.py"
    assert path.exists(), "Shared training actuator implementation is missing"
    # Real delay implementation is independent of the simulation runtime.
    from supermimic.envs.actuators import joint_delay

    monkeypatch.setitem(sys.modules, "_grouped_contract.envs.joint_delay", joint_delay)
    spec = importlib.util.spec_from_file_location(package + ".grouped_actuators", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, spec.name, module)
    return module, actuators.DelayedPDActuator


class Config(SimpleNamespace):
    def copy(self):
        return copy.deepcopy(self)


def make_config(native):
    old = {
        name: Config(
            class_type=native,
            joint_names_expr=[name],
            min_delay=0,
            max_delay=4,
            stiffness=20.0 + k,
            damping=1.0 + k,
            effort_limit=30.0 + k,
            velocity_limit=10.0 + k,
            armature=0.01 + k,
            friction=None,
        )
        for k, name in enumerate(["hip", "ankle", "knee"])
    }
    return SimpleNamespace(
        eval_mode=False, actuator_type="delayed_pd", scene=SimpleNamespace(robot=SimpleNamespace(actuators=old))
    )


def test_training_grouping_preserves_named_parameters_without_mutating_source(grouped_module):
    module, native = grouped_module
    cfg = make_config(native)
    old = cfg.scene.robot.actuators
    module.group_delayed_pd_actuators(cfg)
    grouped = cfg.scene.robot.actuators["delayed_pd_grouped"]
    assert grouped.class_type is module.GroupedDelayedPD
    assert grouped.joint_names_expr == list(old)
    for field in ("stiffness", "damping", "effort_limit", "velocity_limit", "armature"):
        assert getattr(grouped, field) == {name: getattr(value, field) for name, value in old.items()}
    assert grouped.friction is None
    assert all(value.class_type is native for value in old.values())


def test_grouping_rejects_mixed_delays_atomically(grouped_module):
    module, native = grouped_module
    cfg = make_config(native)
    old = cfg.scene.robot.actuators
    old["ankle"].max_delay = 3
    with pytest.raises(ValueError, match="delay bounds"):
        module.group_delayed_pd_actuators(cfg)
    assert cfg.scene.robot.actuators is old


def test_grouping_is_idempotent(grouped_module):
    module, native = grouped_module
    cfg = make_config(native)
    module.group_delayed_pd_actuators(cfg)
    grouped = cfg.scene.robot.actuators
    module.group_delayed_pd_actuators(cfg)
    assert cfg.scene.robot.actuators is grouped


def test_shared_manager_batches_actuators_before_native_scene_construction():
    # The supported direct ManagerBased entry must not rely on CLI opt-in.
    import ast

    source = Path(__file__).parents[2] / "src/supermimic/envs/core/manager_based.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SuperMimicRLEnv")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    calls = [n for n in ast.walk(init) if isinstance(n, ast.Call)]
    grouped = next(n for n in calls if isinstance(n.func, ast.Name) and n.func.id == "group_delayed_pd_actuators")
    native = next(n for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == "__init__")
    assert grouped.lineno < native.lineno


def test_actuator_execution_is_grouped_only(tmp_path):
    from supermimic.cli.train import parse_arguments

    common = ["--data-root", str(tmp_path), "--log-dir", str(tmp_path / "run")]
    for mode in ("prepare", "check", "train", "evaluate"):
        args = parse_arguments(common + ["--mode", mode])
        assert args.training_execution == args.evaluation_execution == "grouped"
    for flag in ("--training-execution", "--evaluation-execution"):
        with pytest.raises(SystemExit):
            parse_arguments(common + [flag, "reference"])
