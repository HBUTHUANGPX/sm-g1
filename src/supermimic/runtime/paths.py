"""Locate a source/release identity; launch the installed module."""
import sys
from pathlib import Path


def project_root():
    for parent in (*Path(__file__).resolve().parents, Path.cwd(), *Path.cwd().parents):
        if (parent / "pyproject.toml").is_file() and (parent / "src/supermimic/cli/train.py").is_file():
            return parent
    raise RuntimeError("Expected a source checkout or exported supermimic release")


def training_command():
    return [sys.executable, "-m", "supermimic", "train"]
