"""Tracked-source hygiene without a manually duplicated file inventory."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "extra,allowed",
    [
        ("src/supermimic/data/new_adapter.py", True),
        ("tests/unit/test_new_adapter.py", True),
        ("src/supermimic/data/private.npz", False),
        ("src/supermimic/private.local.json", False),
        ("docs/private.key", False),
        ("docs/private.local.json", False),
        ("supermimic_g1/old.py", False),
    ],
)
def test_tracked_publication_scope_is_derived_from_package(extra, allowed, tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "pyproject.toml").write_text('[tool.setuptools.packages.find]\nwhere = ["src"]\n')
    path = tmp_path / extra
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# fixture\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    result = subprocess.run(
        [sys.executable, str(ROOT / ".github/check_repository.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is allowed, result.stdout + result.stderr
