"""Root discovery must work in releases without historical command wrappers."""
from pathlib import Path

import pytest
from mimic_baseline.tasks.supermimic.runtime import paths

PACKAGE = Path('mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic')


def layout(root):
    module = root / PACKAGE / 'runtime/paths.py'
    module.parent.mkdir(parents=True)
    module.touch()
    entry = root / 'scripts/train_g1.py'
    entry.parent.mkdir()
    entry.touch()
    cli = root / PACKAGE / 'cli/train.py'
    cli.parent.mkdir()
    cli.touch()
    return module


def test_release_without_old_cli_resolves_root_and_training_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, '__file__', str(layout(tmp_path)))
    assert paths.project_root() == tmp_path
    assert paths.training_entry() == tmp_path / 'scripts/train_g1.py'


def test_unrelated_nested_scripts_do_not_shadow_release_root(tmp_path, monkeypatch):
    module = layout(tmp_path)
    unrelated = module.parent / 'scripts/train_g1.py'
    unrelated.parent.mkdir()
    unrelated.touch()
    monkeypatch.setattr(paths, '__file__', str(module))
    assert paths.project_root() == tmp_path


def test_old_wrapper_alone_is_not_a_supported_release(tmp_path, monkeypatch):
    module = layout(tmp_path)
    (tmp_path / 'scripts/train_g1.py').unlink()
    old = tmp_path / 'mimic_baseline/scripts/supermimic/train_g1.py'
    old.parent.mkdir(parents=True)
    old.touch()
    monkeypatch.setattr(paths, '__file__', str(module))
    with pytest.raises(RuntimeError, match='source checkout or exported G1 release'):
        paths.project_root()
