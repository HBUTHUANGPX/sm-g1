"""Prepare assets through explicit converters."""
import argparse
import sys
from importlib import import_module

COMMANDS = {"download": "download_lafan1", "urdf2mjcf": "urdf_to_mjcf", "mjcf2usd": "mjcf_to_usd", "urdf2usd": "urdf_to_usd"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    for name in COMMANDS:
        commands.add_parser(name, add_help=False, help=name)
    selected, arguments = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    return import_module("supermimic.assets." + COMMANDS[selected.operation]).main(arguments)
