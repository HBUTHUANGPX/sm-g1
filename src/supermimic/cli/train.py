"""Parse training/task options and dispatch the resolved runtime workflow."""
import argparse
import sys
from pathlib import Path

from supermimic.runtime.configuration import task_config_values
from supermimic.runtime.workflows import run


def parse_arguments(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=Path)
    selected, _ = bootstrap.parse_known_args(argv)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Validate prepared data and resolved configuration without simulation")
    p.add_argument("--goal-mode", choices=("reference", "state_relative"), default=None)
    p.add_argument("--actor-recompute", choices=("none", "policy", "full"), default=None)
    p.add_argument("--grad-check", choices=("strict", "device", "off"), default=None)
    p.add_argument("--wm-hidden", type=str, default=None, help="Comma-separated world-model MLP widths, e.g. 1024,1024,1024")
    p.add_argument("--wm-target-mode", choices=("residual", "increment", "semi_implicit"), default=None)
    p.add_argument("--wm-rotation-mode", choices=("6d", "so3"), default=None)
    p.add_argument("--policy-ema", type=float, default=None)
    p.add_argument("--wm-mirror", type=float, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--pi-opt", choices=("adam", "muon"), default=None)
    p.add_argument("--wm-opt", choices=("adam", "muon"), default=None)
    p.add_argument("--pi-lr-mult", type=float, default=None)
    p.add_argument("--lr-decay-ret", type=float, default=None)
    p.add_argument("--lr-decay-len", type=int, default=None)
    p.add_argument("--lr-decay-by", type=int, default=None)
    p.add_argument("--cot-clip", type=float, default=None)
    p.add_argument("--pi-ref-skip", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--kinematics-execution", choices=("reference", "batched", "bounded", "lean"), default="reference")
    p.add_argument("--training-execution", choices=("grouped",), default="grouped")
    p.add_argument("--fk-chunk-size", type=int, default=4096)
    p.add_argument("--evaluation-profile", choices=["strict", "full_clean"], default="strict")
    p.add_argument("--evaluation-execution", choices=["grouped"], default="grouped")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--robot", default="g1")
    p.add_argument("--goal-joints", nargs="+", dest="goal_joint_names")
    p.add_argument("--tracked-bodies", nargs="+", dest="tracked_body_names")
    p.add_argument("--motion-file", type=Path)
    p.add_argument("--robot-urdf", type=Path)
    p.add_argument("--robot-usd", type=Path)
    p.add_argument("--mode", choices=["prepare", "check", "train", "evaluate"], default="check")
    p.add_argument(
        "--recovery",
        dest="recovery_enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    p.add_argument("--actuator-type", choices=["implicit", "delayed_pd"], default=None)
    p.add_argument("--newton-velocity-limits", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--max-delay", type=int, default=None)
    p.add_argument("--backend", choices=["ovphysx", "newton"], default=None)
    p.add_argument("--num-envs", type=int, default=None)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--log-dir", type=Path)
    p.add_argument("--resume", type=Path)
    p.add_argument("--init-weights", type=Path)
    p.add_argument(
        "--small-model",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="64-wide WM/policy for integration checks, not quality claims",
    )
    p.add_argument("--clip-limit", type=int, default=0)
    for name in (
        "buffer_steps",
        "wm_batch",
        "wm_batches",
        "policy_batch",
        "horizon",
        "warmup_steps",
        "critic_epochs",
        "critic_minibatches",
        "save_every",
        "log_every",
    ):
        p.add_argument("--" + name.replace("_", "-"), type=int, default=None)

    values, learning = task_config_values(selected.config, p) if selected.config else ({}, {})
    p.set_defaults(**values)
    args = p.parse_args(argv)
    args.learning = learning
    if args.data_root is None or args.log_dir is None:
        p.error("--data-root and --log-dir are required")
    if args.init_weights and (args.resume or args.mode != "train"):
        p.error("--init-weights requires a new training run and cannot combine with --resume")
    if args.kinematics_execution == "batched" and args.mode != "evaluate":
        p.error("Batched kinematics is supported only in evaluate mode")
    if args.mode != "evaluate" and args.evaluation_profile != "strict":
        p.error("--evaluation-profile is only valid in evaluate mode")
    if args.kinematics_execution in ("bounded", "lean") and args.mode not in ("train", "check"):
        p.error("bounded/lean kinematics is only valid for training/check mode")
    if args.training_execution != "grouped" or args.evaluation_execution != "grouped":
        p.error("Actuator execution supports only grouped")
    if args.fk_chunk_size <= 0:
        p.error("--fk-chunk-size must be positive")
    return args


def main(
    argv=None, *, runner_observers=(), diagnostic_observer=None, prepared_checkpoint=None,
    evaluation_window=None, verify_state_cache=False, kinematics_override=None,
):
    return run(
        parse_arguments(argv), runner_observers=runner_observers,
        diagnostic_observer=diagnostic_observer, prepared_checkpoint=prepared_checkpoint,
        evaluation_window=evaluation_window, verify_state_cache=verify_state_cache,
        kinematics_override=kinematics_override,
    )
