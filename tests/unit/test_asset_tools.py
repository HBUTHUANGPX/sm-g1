"""Asset CLIs stay usable without simulator dependencies or legacy source."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO / "src/supermimic/assets"
NAMES = ["download_lafan1", "urdf_to_mjcf", "mjcf_to_usd"]


@pytest.mark.parametrize("name", NAMES)
def test_installed_module_help_without_simulator(name, tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", f"supermimic.assets.{name}", "--help"], cwd=tmp_path, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    assert "--data-root" in result.stdout


@pytest.mark.parametrize("name", NAMES)
def test_data_root_parsing_without_simulator_imports(name, tmp_path):
    path = TOOLS / f"{name}.py"
    assert path.is_file()
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit):
        module.parse_args([])
    assert module.parse_args(["--data-root", str(tmp_path)]).data_root == tmp_path
    assert "supermimic_g1" not in path.read_text()


def test_download_jobs_use_custom_root_and_pinned_g1_only(tmp_path):
    path = TOOLS / "download_lafan1.py"
    assert path.is_file()
    spec = importlib.util.spec_from_file_location("download_lafan1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from pathlib import PurePosixPath

    files = [PurePosixPath(f"g1/clip{i}.csv") for i in range(40)]
    files += [PurePosixPath("other/skip.csv"), PurePosixPath("robot_description/g1/mesh.obj")]
    jobs = module.build_jobs(files, tmp_path)
    assert len(jobs) == 44
    assert all(destination.is_relative_to(tmp_path) for _, destination in jobs)
    assert sum(destination.parent == tmp_path / "lafan1_g1" for _, destination in jobs) == 40
    assert all(module.REVISION in url for url, _ in jobs[:41])
    with pytest.raises(RuntimeError, match="Expected 40"):
        module.build_jobs(files[1:], tmp_path)


def test_conversion_paths_accept_explicit_non_g1_assets(tmp_path):
    from supermimic.assets import mjcf_to_usd, urdf_to_mjcf
    for module, option, name in [(urdf_to_mjcf, '--urdf', 'robot.urdf'), (mjcf_to_usd, '--mjcf', 'robot.xml')]:
        args = module.parse_args(['--data-root', str(tmp_path), '--robot', 'rx_p2', option, str(tmp_path / name), '--output', str(tmp_path / 'derived')])
        assert args.robot == 'rx_p2'
        assert args.output == tmp_path / 'derived'


def test_usd_conversion_keeps_preset_asset_directory(tmp_path):
    from supermimic.assets import mjcf_to_usd
    args = mjcf_to_usd.parse_args(["--data-root", str(tmp_path)])
    source, output = mjcf_to_usd.conversion_paths(args)
    assert source == tmp_path / "g1_description/g1_29dof.xml"
    assert output == tmp_path / "g1_usd"
    args = mjcf_to_usd.parse_args(["--robot", "rx_p2", "--data-root", str(tmp_path), "--mjcf", str(tmp_path / "rx/robot.xml"), "--output", str(tmp_path / "converted")])
    assert mjcf_to_usd.conversion_paths(args) == (tmp_path / "rx/robot.xml", tmp_path / "converted")
