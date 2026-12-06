"""Launch a pinned experiment using the shared runtime service."""
import argparse
import json
from pathlib import Path

from supermimic.runtime.experiments import run_experiment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="g1")
    for name in ("motion-file", "robot-urdf", "robot-usd"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Continue a saved recovery checkpoint to the absolute iteration target",
    )
    args = parser.parse_args(argv)
    print(json.dumps(run_experiment(**vars(args))))
