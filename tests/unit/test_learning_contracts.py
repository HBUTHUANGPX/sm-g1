"""Learning ABI baseline; frozen source comes from Git, never a second implementation."""

import importlib
import io
import os
import subprocess
import sys
import tempfile
import zipfile
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import gymnasium

ROOT = Path(__file__).resolve().parents[2]
BASE = "d2ce05cc5ed74855d44fc376650bab6a19636b73"
SOURCE_ROOT = "mimic_baseline/source/mimic_baseline"
PREFIX = "supermimic."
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
    legacy = Path(snapshot.name) / SOURCE_ROOT / "mimic_baseline"
    target = Path(snapshot.name) / "supermimic"
    import shutil

    shutil.copytree(legacy / "tasks/supermimic", target)
    for folder in ("robots", "utils", "assets"):
        shutil.copytree(legacy / folder, target / ("historical_" + folder))
    for path in target.rglob("*.py"):
        text = path.read_text().replace("mimic_baseline.tasks.supermimic", "supermimic")
        for folder in ("robots", "utils", "assets"):
            text = text.replace("mimic_baseline." + folder, "supermimic.historical_" + folder)
        path.write_text(text)
    return snapshot


def project_modules():
    return {k: v for k, v in sys.modules.items() if k == "supermimic" or k.startswith("supermimic.")}


@contextmanager
def frozen_imports():
    """Use canonical package names so lazy, absolute and relative imports stay frozen."""
    source = Path(frozen_source().name)
    saved = project_modules()
    registry = gymnasium.registry.copy()
    for task_id in registry:
        if task_id.startswith("SuperMimic-"):
            del gymnasium.registry[task_id]
    for key in saved:
        del sys.modules[key]
    from importlib.abc import MetaPathFinder
    from importlib.machinery import PathFinder

    class FrozenFinder(MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "supermimic":
                return PathFinder.find_spec(fullname, [str(source)])
            return None

    finder = FrozenFinder()
    sys.meta_path.insert(0, finder)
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
        sys.meta_path.remove(finder)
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
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b):
            assert_nested_equal(x, y)
    else:
        assert a == b


def test_supported_learning_imports_do_not_start_simulator():
    code = """
import sys
from supermimic.learning import RunningNorm, WorldModel, RecurrentWorldModel, Policy, DepthPolicy, Critic, HeightCritic
from supermimic.learning.storage import ReplayBuffer
from supermimic.learning.runners.model_based_runner import ModelBasedRunner as Trainer
from tests.helpers.checkpoint_fixtures import build_fixture_models as build_models
assert not any(k.startswith(("isaaclab", "omni.", "newton")) for k in sys.modules)
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_serialized_config_defaults_and_checkpoint_schema_preserved():

    old = baseline_module("learning/config.py")
    from supermimic.learning.config import RunnerCfg
    from supermimic.learning.utils.migrations import checkpoint_record
    current = checkpoint_record(RunnerCfg())
    legacy = old.TrainingConfig().as_dict()
    assert current.keys() == legacy.keys()
    for key in ("robot_name", "hist", "goal_frames", "wm_target_mode", "recovery_enabled"):
        assert current[key] == legacy[key]
