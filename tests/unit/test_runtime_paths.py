"""Source/release identity uses package metadata, never robot scripts."""
import sys

import pytest

from supermimic.runtime import paths


def layout(root):
    module = root / "src/supermimic/runtime/paths.py"
    module.parent.mkdir(parents=True)
    module.touch()
    (root / "pyproject.toml").touch()
    cli = root / "src/supermimic/cli/train.py"
    cli.parent.mkdir()
    cli.touch()
    return module


def test_source_root_and_module_command(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "__file__", str(layout(tmp_path)))
    assert paths.project_root() == tmp_path
    assert paths.training_command() == [sys.executable, "-m", "supermimic", "train"]


def test_metadata_is_required_for_identity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(paths, "__file__", str(layout(tmp_path)))
    (tmp_path / "pyproject.toml").unlink()
    with pytest.raises(RuntimeError, match="supermimic release"):
        paths.project_root()
