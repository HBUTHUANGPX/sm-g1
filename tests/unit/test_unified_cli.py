"""Installed public commands route without loading a simulator."""
import subprocess
import sys

import pytest

from supermimic.cli.main import main


@pytest.mark.parametrize('command', ['train', 'evaluate', 'eval-job', 'eval-after-run', 'experiment', 'profile', 'release', 'assets'])
def test_installed_subcommand_help(command, tmp_path):
    result = subprocess.run([sys.executable, '-m', 'supermimic', command, '--help'], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout


def test_train_routes_arguments_without_reexecution(monkeypatch):
    from supermimic.cli import train
    calls = []
    monkeypatch.setattr(train, 'main', lambda argv: calls.append(argv))
    main(['train', '--robot', 'synthetic', '--mode', 'prepare'])
    assert calls == [['--robot', 'synthetic', '--mode', 'prepare']]


def test_training_command_is_installed_module():
    from supermimic.runtime.paths import training_command
    assert training_command() == [sys.executable, '-m', 'supermimic', 'train']
