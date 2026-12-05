"""Robot-neutral entry point using the original ManagerBased environment and ModelBasedRunner.

This file only prepares inputs, composes existing components and invokes them.
It contains no substitute simulator loop or learning algorithm.
"""

import argparse
import json
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path

from supermimic.learning.utils.checkpoint import Checkpointer


def parse_arguments(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=Path)
    selected, _ = bootstrap.parse_known_args(argv)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--dry-run", action="store_true", help="Validate prepared data and resolved configuration without simulation")
    p.add_argument("--goal-mode", choices=("reference", "state_relative"), default=None)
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
    from supermimic.runtime.configuration import task_config_values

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


def build_tracking_mdp(run, kin, motion):
    import torch

    from supermimic.core.mdp import MDP

    return MDP(
        kin,
        motion,
        torch.zeros(len(kin.joint_names), device=run.runner.device),
        mdp_cfg=run.mdp,
        recovery_enabled=run.runner.algorithm.recovery_enabled,
    )


def main(
    argv=None, *, runner_observers=(), diagnostic_observer=None, prepared_checkpoint=None,
    evaluation_window=None, verify_state_cache=False, kinematics_override=None,
):
    args = parse_arguments(argv)
    import torch

    from supermimic.robots.registry import get_robot
    from supermimic.runtime.preparation import resolve_inputs

    if not args.dry_run:
        args.log_dir.mkdir(parents=True, exist_ok=True)
    paths, urdf, usd = resolve_inputs(args)
    output = paths[0] if args.motion_file else paths[0].parent
    if args.mode == "prepare":
        run_prepare(args, paths, urdf, usd)
        return
    from supermimic.runtime.configuration import resolve_run

    locations = dict(
        device="cuda:0", log_dir=str(args.log_dir), urdf=str(urdf), robot_usd=str(usd), motion_file=str(output)
    )
    saved = (
        Checkpointer.load(prepared_checkpoint if prepared_checkpoint is not None else args.resume, map_location="cpu")
        if args.resume else None
    )
    weights = Checkpointer.load(args.init_weights, map_location="cpu") if args.init_weights else None
    run = resolve_run(args, locations, saved, weights_checkpoint=weights)
    cfg = run.task
    runner = run.runner
    alg = runner.algorithm
    execution = run.execution
    if execution.mode == "train" and not args.resume and (args.log_dir / "last.pt").exists():
        raise ValueError("Output already contains a checkpoint; use --resume or a new log directory")
    if args.dry_run:
        from supermimic.runtime.preparation import validate_prepared_inputs
        result = validate_prepared_inputs(args, paths, urdf, usd)
        print(json.dumps(dict(preflight_passed=True, robot=cfg.robot_name, **result)))
        return
    from isaaclab.app import launch_simulation

    from supermimic.data.motion import MotionLib
    from supermimic.envs.configs.tracking import TrackingEnvCfg
    from supermimic.envs.manager_based import (
        SuperMimicRLEnv,
        SuperMimicTrainingEnv,
    )

    torch.manual_seed(runner.seed)
    kin = get_robot(cfg.robot_name).kinematics(
        run.data.urdf,
        runner.device,
        cfg=cfg,
        execution=kinematics_override or execution.kinematics_execution,
        chunk_size=execution.fk_chunk_size,
    )
    motion = (
        MotionLib.from_yaml(paths[0], kin, runner.device) if args.motion_file else MotionLib(paths, kin, runner.device)
    )
    if execution.mode == "evaluate":
        num_envs = len(motion.names)
    else:
        num_envs = alg.num_envs
    mdp = build_tracking_mdp(run, kin, motion)
    env_cfg_type = TrackingEnvCfg
    if execution.mode == "evaluate":
        from supermimic.envs.evaluation import TrackingEvaluationEnvCfg

        env_cfg_type = TrackingEvaluationEnvCfg
    env_cfg = env_cfg_type(
        goal_mode=alg.goal_mode,
        robot_name=cfg.robot_name,
        goal_joint_names=cfg.goal_joint_names,
        tracked_body_names=cfg.tracked_body_names,
        torso_body_name=kin.spec.recovery_anchor or kin.spec.root_body_name,
        min_delay=0,
        backend=execution.backend,
        newton_velocity_limits=cfg.newton_velocity_limits,
        self_collisions=cfg.self_collisions,
        recovery_enabled=alg.recovery_enabled,
        actuator_type=cfg.actuator_type,
        max_delay=cfg.max_delay,
        actor_relative_orientation=runner.actor.use_relative_orientation,
        robot_usd=run.data.robot_usd,
        robot_urdf=run.data.urdf,
        ground_usd=str(run.data.data_root.resolve() / "ground/default_ground_plane.usda"),
        eval_mode=execution.mode == "evaluate",
    )
    if execution.mode == "evaluate":
        env_cfg.verify_state_cache = verify_state_cache
        env_cfg.kinematics_execution = execution.kinematics_execution
        env_cfg.evaluation_execution = execution.evaluation_execution
        env_cfg.evaluation_profile = execution.evaluation_profile
        env_cfg.evaluation_clip_steps = int((motion.original_clip_end - motion.clip_start).max().item())
    env_cfg.scene.num_envs = num_envs
    env_cfg.commands.motion.goal_frames = alg.goal_frames
    env_cfg.commands.motion.gamma = alg.gamma
    env_cfg.sim.device = runner.device
    if execution.mode == "check" and not alg.recovery_enabled:
        env_cfg.episode_length_s = 0.04
        env_cfg.reset_noise = False
    with launch_simulation(env_cfg.sim, {"viz": "none", "device": runner.device}):
        from supermimic.envs.evaluation import TrackingEvaluationEnv

        env_type = TrackingEvaluationEnv if execution.mode == "evaluate" else SuperMimicRLEnv
        managed = env_type(cfg=env_cfg, motion=motion, mdp=mdp)
        with training_environment(managed, SuperMimicTrainingEnv) as env:
            env.reset()
            if execution.mode == "check":
                run_check(args, run.contract_settings(), env)
                return

            from supermimic.learning.networks.factory import build_models

            wm, policy, critic = build_models(runner, layout=mdp.layout)
            if execution.mode == "evaluate":
                run_evaluate(args, run, managed, env, motion, mdp, policy, kin, saved, window=evaluation_window)
                return
            run_train(
                args, run, env, motion, mdp, wm, policy, critic, urdf, usd,
                checkpoint=saved, weights_checkpoint=weights,
                observers=runner_observers, diagnostic_observer=diagnostic_observer,
            )


def run_prepare(args, paths, urdf, usd):
    from supermimic.runtime.preparation import validate_prepared_inputs

    print(json.dumps(validate_prepared_inputs(args, paths, urdf, usd)))


def run_check(args, cfg, env):

    from supermimic.envs.diagnostics import check_environment, check_recovery_environment
    from supermimic.robots.registry import get_robot

    result = (
        check_recovery_environment(env, **get_robot(cfg.robot_name).validation_options())
        if cfg.recovery_enabled else check_environment(env)
    )
    (args.log_dir / "environment.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


def run_evaluate(args, run, managed, env, motion, mdp, policy, kin, ck, *, window=None):
    cfg = run.contract_settings()
    from supermimic.contracts.execution import validate_robot_contract

    if not args.resume:
        raise ValueError("Evaluation requires --resume")
    from supermimic.core.mdp_serialization import checkpoint_mdp
    from supermimic.envs.control_contract import control_signature

    if checkpoint_mdp(ck) != mdp.mdp_cfg:
        raise ValueError("Evaluation mdp configuration differs from checkpoint")
    validate_robot_contract(
        ck,
        kin.spec,
        mdp.layout,
        config=cfg,
        control=control_signature(managed),
        evaluation_profile=run.execution.evaluation_profile,
    )
    managed.action_limit = policy.action_limit
    policy.load_state_dict(ck["policy"])
    policy.eval()
    from supermimic.evaluation import (
        evaluate_tracking,
        write_results,
    )
    from supermimic.evaluation.profiles import (
        runtime_profile,
    )

    audit = runtime_profile(managed, run.execution.evaluation_profile)
    from supermimic.evaluation.rollout import (
        RolloutProgress,
    )

    try:
        with window if window is not None else nullcontext():
            records = evaluate_tracking(
                env,
                motion,
                mdp,
                policy,
                goal_frames=cfg.goal_frames,
                goal_mode=cfg.goal_mode,
                hist=cfg.hist,
                use_original_lengths=True,
                no_termination=run.execution.evaluation_profile == "full_clean",
                progress_callback=RolloutProgress(args.log_dir),
                **({"max_steps": window.steps} if window is not None else {}),
            )
    finally:
        if window is not None:
            ep_step = getattr(env, "ep_step", None)
            window.measured_steps = int(ep_step.max().item()) if ep_step is not None and ep_step.numel() else 0
            window.checked_reads = getattr(managed, "verified_state_reads", 0)
    if window is not None:
        return
    audit["after_rollout"] = runtime_profile(managed, run.execution.evaluation_profile)
    (args.log_dir / "runtime_profile.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if run.execution.evaluation_profile == "full_clean":
        from supermimic.evaluation.reporting import (
            write_clean_results,
        )

        write_results = write_clean_results
    write_results(
        args.log_dir,
        records,
        metadata={
            "evaluation": audit,
            "robot": cfg.robot_name,
            "environment": "SuperMimicRLEnv",
            "backend": run.execution.backend,
            "kinematics_execution": run.execution.kinematics_execution,
        },
    )
    print(
        json.dumps(
            {
                "clips": len(records),
                ("covered_clips" if run.execution.evaluation_profile == "full_clean" else "completed"): sum(
                    r["completed"] for r in records
                ),
            }
        )
    )


def run_train(args, run, env, motion, mdp, wm, policy, critic, urdf, usd, *, checkpoint=None, weights_checkpoint=None, observers=(), diagnostic_observer=None):

    import torch

    from supermimic.core.mdp import normalize_xi, unflatten_state

    cfg = run.runner
    from supermimic.learning.runners.model_based_runner import ModelBasedRunner
    from supermimic.learning.storage import ReplayBuffer
    from supermimic.learning.utils.logger import JsonlLogger
    from supermimic.runtime.training import training_components

    replay = ReplayBuffer(
        cfg.replay,
        cfg.algorithm.num_envs,
        cfg.device,
        layout=mdp.layout,
        recovery_enabled=cfg.algorithm.recovery_enabled,
    )
    from supermimic.runtime.provenance import input_provenance

    inputs_identity = input_provenance(motion, urdf, usd)
    components = training_components(
        env,
        replay,
        mdp,
        wm,
        policy,
        critic,
        partial(unflatten_state, layout=mdp.layout),
        partial(normalize_xi, layout=mdp.layout, ranges=mdp.domain_rand_cfg),
        run,
        logger=JsonlLogger(args.log_dir / "train.jsonl"),
        provenance={
            "inputs": inputs_identity,
            "environment": "original SuperMimicRLEnv",
            "robot": run.task.robot_name,
            "small_model": run.execution.small_model,
            "backend": run.execution.backend,
            "kinematics_execution": run.execution.kinematics_execution,
            "actuator_execution": run.execution.training_execution,
            "fk_chunk_size": run.execution.fk_chunk_size if run.execution.kinematics_execution == "bounded" else None,
        },
    )
    trainer = ModelBasedRunner(*components, observers=observers)
    trainer.algorithm.diagnostic_observer = diagnostic_observer
    if args.resume:
        trainer.load_checkpoint(checkpoint)
    if args.init_weights:
        trainer.checkpointer.load_weights(weights_checkpoint, source_path=args.init_weights)
    trainer.train()
    assert trainer.iteration == cfg.iterations
    for model in (wm, policy, critic):
        assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    print(json.dumps({"iteration": trainer.iteration, "finite_parameters": True}))


@contextmanager
def training_environment(managed, wrapper_type):
    """Own exactly one native environment, including adapter construction failure."""
    env = None
    try:
        env = wrapper_type(managed)
        yield env
    finally:
        if env is None:
            managed.close()
        else:
            env.close()
