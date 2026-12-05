"""Installed multi-robot command line."""
import argparse
import sys
from importlib import import_module

COMMANDS = {
    "train": "train", "evaluate": "evaluate", "eval-job": "evaluation_job",
    "eval-after-run": "evaluate_after_run", "experiment": "experiment",
    "profile": "profile", "release": "release", "assets": "assets",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in COMMANDS:
        commands.add_parser(name, add_help=False, help=f"{name} workflow")
    selected, arguments = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    return import_module("supermimic.cli." + COMMANDS[selected.command]).main(arguments)
