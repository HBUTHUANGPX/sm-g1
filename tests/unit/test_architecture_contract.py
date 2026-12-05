"""Architecture boundaries and simulator-free import contracts."""

import ast
import importlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "supermimic"
MAP = {
    str(p): ".".join(p.relative_to(ROOT / "src/supermimic").with_suffix("").parts)
    for p in (ROOT / "src/supermimic").rglob("*.py")
    if p.name != "__init__.py"
}


def test_canonical_cpu_modules_import_without_simulator():
    for canonical in MAP.values():
        if canonical.startswith(("core.", "data.", "learning.", "runtime.")):
            assert importlib.import_module(PREFIX + "." + canonical) is not None


def test_real_package_import_does_not_load_simulator():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    code = 'import sys; from supermimic.learning.trainer import Trainer; assert not any(k.startswith(("isaaclab", "omni.")) for k in sys.modules)'
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_public_and_legacy_cli_help_do_not_launch_simulator():
    for base in (ROOT / "scripts", ROOT / "mimic_baseline/scripts/supermimic"):
        for script in ("train_g1", "evaluate_g1", "run_g1_experiment", "export_g1_release"):
            result = subprocess.run(
                [sys.executable, str(base / (script + ".py")), "--help"], capture_output=True, text=True, check=True
            )
            assert "usage:" in result.stdout


def test_registered_g1_tasks_use_canonical_manager_environment():
    import gymnasium

    for task in ("SuperMimic-Flat-G1-v0", "SuperMimic-Recovery-G1-v0"):
        spec = gymnasium.spec(task)
        assert spec.entry_point.endswith("envs.manager_based:SuperMimicRLEnv")
        assert "envs.configs.g1:" in spec.kwargs["env_cfg_entry_point"]


def test_optional_rollout_archive_keeps_original_module_location():
    path = ROOT / "src/supermimic/evaluation/rollout.py"
    imports = [n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.ImportFrom)]
    archive = next(n for n in imports if any(a.name == "RolloutRecorder" for a in n.names))
    assert archive.level == 0 and archive.module == PREFIX + ".rollout_archive"


def test_incomplete_erp_environment_is_not_advertised():
    import gymnasium

    assert "SuperMimic-ERP-RXP2-v0" not in gymnasium.registry
    for task in (
        "SuperMimic-Flat-G1-v0",
        "SuperMimic-Recovery-G1-v0",
        "SuperMimic-Evaluation-G1-v0",
        "SuperMimic-Flat-RXP2-v0",
    ):
        assert task in gymnasium.registry


def test_retired_tracking_sim_is_not_a_public_environment():
    import importlib.util

    assert importlib.util.find_spec(PREFIX + ".env") is None
    assert importlib.util.find_spec(PREFIX + ".envs.legacy") is None
    assert importlib.util.find_spec(PREFIX + ".env_managed") is not None
    assert importlib.util.find_spec(PREFIX + ".envs.manager_based") is not None


def test_task_root_contains_only_registration_and_required_manager_alias():
    package = ROOT / "src/supermimic"
    assert {p.name for p in package.glob("*.py")} == {"__init__.py", "__main__.py", "env_managed.py"}
    assert not (package / "mdp").exists()


def test_installed_cpu_layers_import_outside_repository_without_simulator(tmp_path):
    modules = [
        PREFIX + "." + name
        for name in MAP.values()
        if name.startswith(("contracts.", "core.", "data.", "learning.", "evaluation.", "cli.", "runtime."))
    ]
    code = """
import importlib
import importlib.abc
import sys

class NoSimulator(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"isaaclab", "omni", "warp", "mujoco", "newton"}:
            raise ModuleNotFoundError("Simulator forbidden in CPU package contract: " + fullname)
        return None

sys.meta_path.insert(0, NoSimulator())
for name in MODULES:
    importlib.import_module(name)
""".replace("MODULES", repr(modules))
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, check=True)
