"""Installed multi-robot command line."""
import argparse
import sys
from importlib import import_module

COMMANDS = {
    "train": ("train", "main"), "evaluate": ("evaluate", "main"),
    "eval-job": ("evaluate", "job_main"), "eval-after-run": ("evaluate", "after_run_main"),
    "experiment": ("experiment", "main"), "assets": ("assets", "main"),
    "profile": ("dev.profile", "main"), "release": ("dev.release", "main"),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        commands.add_parser(name, add_help=False, help=f"{name} workflow")
    selected, arguments = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    module, entrypoint = COMMANDS[selected.command]
    return getattr(import_module("supermimic.cli." + module), entrypoint)(arguments)
