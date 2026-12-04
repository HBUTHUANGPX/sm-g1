"""Learning ABI baseline; frozen source comes from Git, never a second implementation."""
from contextlib import contextmanager
from functools import cache
import importlib
import io
import tempfile
import zipfile
import os
from pathlib import Path
import subprocess
import sys
import gymnasium

ROOT = Path(__file__).resolve().parents[3]
BASE = "d2ce05cc5ed74855d44fc376650bab6a19636b73"
SOURCE_ROOT = "mimic_baseline/source/mimic_baseline"
PREFIX = "mimic_baseline.tasks.supermimic."
_frozen_modules = {}


@cache
def frozen_source():
    # Materialize immutable source only in a temporary directory for this process.
    snapshot = tempfile.TemporaryDirectory()
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", BASE, SOURCE_ROOT + "/mimic_baseline"],
        cwd=ROOT,
    )
    with zipfile.ZipFile(io.BytesIO(archive)) as files:
        files.extractall(snapshot.name)
    return snapshot


def project_modules():
    return {k: v for k, v in sys.modules.items()
            if k == "mimic_baseline" or k.startswith("mimic_baseline.")}


@contextmanager
def frozen_imports():
    """Use canonical package names so lazy, absolute and relative imports stay frozen."""
    source = Path(frozen_source().name) / SOURCE_ROOT
    saved = project_modules()
    registry = gymnasium.registry.copy()
    for task_id in registry:
        if task_id.startswith("SuperMimic-"):
            del gymnasium.registry[task_id]
    for key in saved:
        del sys.modules[key]
    sys.path.insert(0, str(source))
    sys.modules.update(_frozen_modules)
    try:
        yield
        for module in project_modules().values():
            if getattr(module, "__file__", None):
                assert Path(module.__file__).is_relative_to(source)
    finally:
        _frozen_modules.update(project_modules())
        for key in project_modules():
            del sys.modules[key]
        sys.modules.update(saved)
        sys.path.remove(str(source))
        gymnasium.registry.clear()
        gymnasium.registry.update(registry)


def baseline_module(relative):
    with frozen_imports():
        return importlib.import_module(PREFIX + relative.removesuffix(".py").replace("/", "."))


def assert_nested_equal(a, b):
    import torch
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and a.dtype == b.dtype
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
from mimic_baseline.tasks.supermimic.learning.storage import ReplayBuffer
from mimic_baseline.tasks.supermimic.learning.trainer import Trainer
from mimic_baseline.tasks.supermimic.runtime.configuration import build_models, build_g1_models
assert not any(k.startswith(("isaaclab", "omni.", "newton")) for k in sys.modules)
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "mimic_baseline/source/mimic_baseline"))
    subprocess.run([sys.executable, "-c", code], env=env, check=True)

def test_serialized_config_defaults_and_checkpoint_schema_preserved():
    from mimic_baseline.tasks.supermimic.learning.config import TrainingConfig
    from mimic_baseline.tasks.supermimic.learning.utils.checkpoint import CheckpointOps
    import inspect
    old = baseline_module("learning/config.py")
    current = TrainingConfig().as_dict()
    legacy = old.TrainingConfig().as_dict()
    assert current.keys() == legacy.keys()
    for key in ("robot_name", "hist", "goal_frames", "wm_target_mode", "recovery_enabled"):
        assert current[key] == legacy[key]
    old_module = baseline_module("learning/checkpoint.py")
    old_checkpoint = old_module.CheckpointMixin
    for name in ("checkpoint", "save_checkpoint", "load_checkpoint", "load_weights"):
        assert inspect.signature(getattr(CheckpointOps, name)) == inspect.signature(getattr(old_checkpoint, name))
