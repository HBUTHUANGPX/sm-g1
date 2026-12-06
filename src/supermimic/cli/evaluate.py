"""Single evaluation, pinned job and post-run queue command parsing."""
import argparse
import json
from pathlib import Path

from supermimic.evaluation.profiles import PROFILES
from supermimic.runtime.evaluation import evaluate, run_job, run_queue


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kinematics-execution", choices=("reference", "batched"), default="reference")
    parser.add_argument("--execution", choices=["grouped"], default="grouped")
    parser.add_argument("--scheduling", choices=["sequential", "parallel"], default="sequential")
    parser.add_argument("--robot", default="g1")
    for name in ("motion-file", "robot-urdf", "robot-usd"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--profile",
        choices=(*PROFILES, "both"),
        default="strict",
        help="Strict tracking or full clean trajectory coverage; both uses the selected scheduling mode",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate checkpoint and data without launching the simulator",
    )
    print(json.dumps(evaluate(**vars(parser.parse_args(argv))), indent=2))

def job_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kinematics-execution", choices=("reference", "batched"), default="batched")
    parser.add_argument("--robot")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--profile", choices=("both", "strict", "full_clean"), default="both")
    parser.add_argument("--execution", choices=("grouped",), default="grouped")
    parser.add_argument("--scheduling", choices=("sequential", "parallel"), default="parallel")
    run_job(**vars(parser.parse_args(argv)))



def after_run_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="g1")
    for name in ("motion-file", "robot-urdf", "robot-usd"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--wait-run", type=Path, required=True)
    parser.add_argument("--expected-training-revision", required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--target-iteration", type=int, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--timeout",
        type=float,
        default=48 * 3600,
        help="Maximum waiting time in seconds",
    )
    parser.add_argument("--poll", type=float, default=60, help="Polling interval in seconds")
    print(json.dumps(run_queue(**vars(parser.parse_args(argv))), indent=2))
