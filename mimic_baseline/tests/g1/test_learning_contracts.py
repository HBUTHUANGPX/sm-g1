"""Learning ABI baseline; frozen source comes from Git, never a second implementation."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import types
import pytest

ROOT = Path(__file__).resolve().parents[3]
BASE = "d2ce05cc5ed74855d44fc376650bab6a19636b73"
SRC = "mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/"
PREFIX = "mimic_baseline.tasks.supermimic."

def baseline_module(relative):
    if not (ROOT / ".git").exists():
        pytest.skip("Frozen learning comparison requires Git checkout")
    result = subprocess.run(["git", "show", BASE + ":" + SRC + relative],
                            cwd=ROOT, text=True, capture_output=True)
    if result.returncode:
        pytest.fail("Frozen baseline missing; fetch repository history: " + result.stderr)
    name = PREFIX + relative[:-3].replace("/", ".").replace("learning.", "learning._baseline_", 1)
    module = types.ModuleType(name)
    module.__source__ = result.stdout
    module.__package__ = PREFIX + relative.rsplit("/", 1)[0].replace("/", ".")
    sys.modules[name] = module
    exec(compile(result.stdout, str(ROOT / SRC / relative), "exec"), module.__dict__)
    return module

def assert_nested_equal(a, b):
    import torch
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert list(a) == list(b)
        for key in a: assert_nested_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b): assert_nested_equal(x, y)
    else:
        assert a == b

def test_supported_learning_imports_do_not_start_simulator():
    code = """
import sys
from mimic_baseline.tasks.supermimic.learning.models import RunningNorm, WorldModel, RecurrentWorldModel, Policy, DepthPolicy, Critic, HeightCritic
from mimic_baseline.tasks.supermimic.learning.replay import ReplayBuffer
from mimic_baseline.tasks.supermimic.learning.trainer import Trainer
from mimic_baseline.tasks.supermimic.runtime.configuration import build_models, build_g1_models
assert not any(k.startswith(("isaaclab", "omni.", "newton")) for k in sys.modules)
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "mimic_baseline/source/mimic_baseline"))
    subprocess.run([sys.executable, "-c", code], env=env, check=True)

def test_serialized_config_defaults_and_checkpoint_schema_preserved():
    import ast
    from mimic_baseline.tasks.supermimic.learning.config import TrainingConfig
    from mimic_baseline.tasks.supermimic.learning.checkpoint import CheckpointMixin
    import inspect
    import textwrap
    old = baseline_module("learning/config.py")
    assert TrainingConfig().as_dict() == old.TrainingConfig().as_dict()
    assert list(TrainingConfig.__dataclass_fields__) == list(old.TrainingConfig.__dataclass_fields__)
    old_module = baseline_module("learning/checkpoint.py")
    old_checkpoint = old_module.CheckpointMixin
    for name in ("checkpoint", "save_checkpoint", "load_checkpoint", "load_weights"):
        assert inspect.signature(getattr(CheckpointMixin, name)) == inspect.signature(getattr(old_checkpoint, name))
    def keys(source):
        node = ast.parse(textwrap.dedent(source))
        return {k.value for n in ast.walk(node) if isinstance(n, ast.Dict)
                for k in n.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    old_node = next(n for n in ast.parse(old_module.__source__).body if isinstance(n, ast.ClassDef))
    old_method = next(n for n in old_node.body if isinstance(n, ast.FunctionDef) and n.name == "checkpoint")
    assert keys(inspect.getsource(CheckpointMixin.checkpoint)) == keys(ast.unparse(old_method))
