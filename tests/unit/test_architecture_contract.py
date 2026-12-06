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
        if canonical.startswith(("math.", "tasks.tracking.", "data.", "learning.", "runtime.")):
            assert importlib.import_module(PREFIX + "." + canonical) is not None


def test_real_package_import_does_not_load_simulator():
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    code = 'import sys; from supermimic.learning.runners.model_based_runner import ModelBasedRunner as Trainer; assert not any(k.startswith(("isaaclab", "omni.")) for k in sys.modules)'
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_installed_cli_help_without_simulator():
    for command in ("train", "evaluate", "experiment", "release"):
        result = subprocess.run([sys.executable, "-m", "supermimic", command, "--help"], capture_output=True, text=True, check=True)
        assert "usage:" in result.stdout


def test_single_tracking_registration_is_robot_neutral():
    import gymnasium

    importlib.import_module(PREFIX)

    registered = {name for name in gymnasium.registry if name.startswith("SuperMimic-")}
    assert registered == {"SuperMimic-Tracking-v0"}
    spec = gymnasium.spec("SuperMimic-Tracking-v0")
    assert spec.entry_point == "supermimic.envs.configs.tracking:make_tracking_env"
    assert "robots." not in spec.kwargs["env_cfg_entry_point"]


def test_optional_rollout_archive_keeps_original_module_location():
    path = ROOT / "src/supermimic/evaluation/rollout.py"
    imports = [n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n, ast.ImportFrom)]
    archive = next(n for n in imports if any(a.name == "RolloutRecorder" for a in n.names))
    assert archive.level == 0 and archive.module == PREFIX + ".rollout_archive"


def test_incomplete_erp_environment_is_not_advertised():
    import gymnasium

    assert "SuperMimic-ERP-RXP2-v0" not in gymnasium.registry


def test_retired_tracking_sim_is_not_a_public_environment():
    import importlib.util

    assert importlib.util.find_spec(PREFIX + ".env") is None
    assert importlib.util.find_spec(PREFIX + ".envs.legacy") is None
    assert importlib.util.find_spec(PREFIX + ".env_managed") is None
    assert importlib.util.find_spec(PREFIX + ".envs.core.manager_based") is not None


def test_task_root_contains_only_registration_and_required_manager_alias():
    package = ROOT / "src/supermimic"
    assert {p.name for p in package.glob("*.py")} == {"__init__.py", "__main__.py"}
    assert not (package / "mdp").exists()


def test_installed_cpu_layers_import_outside_repository_without_simulator(tmp_path):
    modules = [
        PREFIX + "." + name
        for name in MAP.values()
        if name.startswith(("contracts.", "math.", "tasks.tracking.", "data.", "learning.", "evaluation.", "cli.", "runtime."))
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


def _hot_index_violations(source):
    errors = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Subscript):
            continue
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else (node.slice,)
        if any(isinstance(i, ast.List) or (
            isinstance(i, ast.Call) and isinstance(i.func, ast.Name) and i.func.id == "list"
        ) for i in indices):
            errors.append(node.lineno)
    return errors


def test_hot_index_guard_catches_direct_and_multiaxis_lists():
    assert _hot_index_violations("x[list(ids)]; x[:, list(ids)]; x[..., [4, 2, 1]]") == [1, 1, 1]
    assert _hot_index_violations("x[:, ids]; x[..., :3]; values = list(ids)") == []


def test_hot_layers_use_cached_tensor_or_slice_indices():
    roots = ("envs/mdp", "tasks/tracking", "math", "learning/algorithms", "learning/modules")
    errors = [
        f"{path.relative_to(ROOT)}:{line}"
        for name in roots
        for path in (ROOT / "src/supermimic" / name).rglob("*.py")
        for line in _hot_index_violations(path.read_text())
    ]
    assert not errors, errors


def test_modules_do_not_reexport_identical_import_aliases():
    errors = [
        f"{path.relative_to(ROOT)}:{node.lineno}:{alias.name}"
        for path in (ROOT / "src/supermimic").rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names if alias.name == alias.asname
    ]
    assert not errors, errors


def test_invalid_rxp2_actuator_is_rejected_before_private_asset_import():
    import pytest

    from supermimic.robots.rxp2.asset import make_robot_cfg

    with pytest.raises(ValueError, match="Only actuator_type"):
        make_robot_cfg(actuator_type="unsupported")


def test_v3_package_responsibilities_and_tracking_dependency_direction():
    package = ROOT / "src/supermimic"
    for name in ("math", "tasks/tracking", "data/converters", "robots/synthetic", "envs/core", "envs/physics", "envs/inspection"):
        assert (package / name / "__init__.py").is_file(), name
    assert not (package / "core").exists()
    for name in ("math", "tasks/tracking"):
        for path in (package / name).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.ImportFrom):
                    assert not (node.module or "").startswith("supermimic.envs"), path


def test_default_environment_is_public_synthetic_with_supported_pd():
    tree = ast.parse((ROOT / "src/supermimic/envs/configs/base.py").read_text())
    cfg = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SuperMimicEnvCfg")
    values = {n.target.id: n.value.value for n in cfg.body if isinstance(n, ast.AnnAssign) and isinstance(n.value, ast.Constant)}
    assert values["robot_name"] == "synthetic"
    assert values["actuator_type"] is None
    from supermimic.robots.registry import get_robot
    assert get_robot("synthetic").default_actuator_type == "delayed_pd"
    assert get_robot("rx_p2").default_actuator_type == "delayed_torque_speed"


def test_provenance_hashes_installed_converter_after_package_move(tmp_path):
    import hashlib
    from types import SimpleNamespace

    from supermimic.data.converters import lafan1
    from supermimic.robots.synthetic.data import write_inputs
    from supermimic.runtime.provenance import input_provenance

    paths, urdf, asset = write_inputs(tmp_path)
    motion = SimpleNamespace(paths=paths, names=["clip_0", "clip_1"], original_clip_len=[51, 76], clip_len=[51, 76])
    provenance = input_provenance(motion, urdf, asset)
    assert provenance["converter_sha256"] == hashlib.sha256(Path(lafan1.__file__).read_bytes()).hexdigest()


def test_cli_workflows_have_runtime_owners_and_no_reverse_dependency():
    package = ROOT / "src/supermimic"
    train = ast.parse((package / "cli/train.py").read_text())
    assert {n.name for n in train.body if isinstance(n, ast.FunctionDef)} == {"parse_arguments", "main"}
    for name in ("evaluation_job.py", "evaluate_after_run.py", "profile.py", "release.py"):
        assert not (package / "cli" / name).exists()
    for name in ("workflows.py", "evaluation.py"):
        assert (package / "runtime" / name).is_file()
    for path in (package / "runtime").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("supermimic.cli"), path
