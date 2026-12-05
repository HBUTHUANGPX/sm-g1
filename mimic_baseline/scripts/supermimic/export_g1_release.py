"""Compatibility entry point for ManagerBased G1 release."""

from pathlib import Path
import sys

from supermimic.cli.release import main, export_release

if __name__ == "__main__":
    main()
