"""Resolve application settings and the learning/checkpoint boundary."""

import argparse
import json
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from supermimic.learning.config import RunnerCfg
from supermimic.learning.config.runner import update_learning, validate_learning
from supermimic.learning.utils.checkpoint import Checkpointer
from supermimic.learning.utils.migrations import checkpoint_record, config_bindings
from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG, MdpCfg
from supermimic.tasks.tracking.mdp_serialization import THRESHOLDS, checkpoint_mdp, update_mdp


def restore_run_config(checkpoint, overrides, *, small_model=None):
    checkpoint = Checkpointer.load(checkpoint)
    config = dict(checkpoint["config"])
    robot = config.get("robot_name", "")
    if checkpoint.get("format") != "supermimic-" + robot.replace("_", "-") + "-v1":
        raise ValueError("Expected an original ManagerBased checkpoint")
    config.setdefault("newton_velocity_limits", False)
    config.setdefault("recovery_enabled", False)
    config.setdefault(
        "self_collisions",
        checkpoint.get("provenance", {}).get("backend", "ovphysx") != "newton",
    )
    if config.get("perception", False):
        raise ValueError("Expected proprioceptive configuration")
    saved_small = bool(checkpoint.get("provenance", {}).get("small_model", False))
    if small_model is not None and small_model != saved_small:
        raise ValueError("small_model differs from checkpoint architecture")
    relocatable = {
        "iterations",
        "log_dir",
        "device",
        "urdf",
        "robot_usd",
        "motion_file",
        "save_every",
        "log_every",
        "actor_recompute",
        "grad_check",
    }
    for name, value in overrides.items():
        old = config.get(name)
        equal = (
            tuple(value) == tuple(old)
            if isinstance(value, (tuple, list)) and isinstance(old, (tuple, list))
            else value == old
        )
        if name not in relocatable and not equal:
            raise ValueError(f"{name} differs from checkpoint; resume preserves training settings")
        if not equal:
            config[name] = value
    return config, saved_small


def resolve_backend(requested, checkpoint):
    saved = checkpoint.get("provenance", {}).get("backend", "ovphysx") if checkpoint else None
    backend = requested or saved or "ovphysx"
    if backend not in ("newton", "ovphysx"):
        raise ValueError(f"Unknown backend: {backend}")
    if saved is not None and backend != saved:
        raise ValueError("backend differs from checkpoint; resume preserves physics")
    return backend


# Sections constrain responsibility without introducing another config framework.
_TASK_CONFIG_FIELDS = {
    "robot": {"robot", "robot_urdf", "robot_usd", "actuator_type", "max_delay"},
    "data": {"data_root", "motion_file", "clip_limit"},
    "task": {"goal_joint_names", "tracked_body_names", "recovery_enabled", "goal_mode"},
    "algorithm": {
        "buffer_steps",
        "wm_batch",
        "wm_batches",
        "policy_batch",
        "horizon",
        "warmup_steps",
        "critic_epochs",
        "critic_minibatches",
        "actor_recompute",
        "grad_check",
    },
    "execution": {
        "mode",
        "backend",
        "num_envs",
        "iterations",
        "log_dir",
        "resume",
        "small_model",
        "init_weights",
        "save_every",
        "log_every",
        "kinematics_execution",
        "training_execution",
        "fk_chunk_size",
        "newton_velocity_limits",
    },
    "evaluation": {"evaluation_profile", "evaluation_execution"},
}


def task_config_values(path, parser):
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise ValueError("Expected task configuration sections")
    options = {action.dest: action for action in parser._actions}
    values, learning = {}, {}
    bindings = {key: (group, name) for group, entries in config_bindings(RunnerCfg()) for name, key in entries.items()}

    def group(name, values):
        if not isinstance(values, dict) or set(values).intersection(learning.get(name, {})):
            raise ValueError(f"Duplicate or invalid learning group {name}")
        learning.setdefault(name, {}).update(values)

    mdp = payload.pop("mdp", {})
    update_mdp(DEFAULT_MDP_CFG, mdp)
    task_entries = payload.get("task", {})
    if isinstance(task_entries, dict):
        aliases = {name: task_entries.pop(name) for name in THRESHOLDS if name in task_entries}
        if aliases.keys() & mdp.get("reward", {}).keys():
            raise ValueError("Duplicate mdp reward threshold in task")
        if aliases:
            mdp["reward"] = {**mdp.get("reward", {}), **aliases}
            update_mdp(DEFAULT_MDP_CFG, mdp)
    values["mdp_overrides"] = mdp
    for section, entries in payload.items():
        if not isinstance(entries, dict):
            raise ValueError(f"Invalid section {section}")
        if section == "learning":
            for name, values_by_name in entries.items():
                group(name, values_by_name)
            continue
        if section in ("actor", "critic", "world_model", "optim", "replay"):
            group(section, entries)
            continue
        if section == "networks":
            for name, settings in entries.items():
                if name not in ("actor", "critic", "world_model"):
                    raise ValueError(f"Unknown network {name}")
                group(name, settings)
            continue
        if section == "algorithm":
            entries = dict(entries)
            if "optim" in entries:
                group("optim", entries.pop("optim"))
            native = {key: entries.pop(key) for key in list(entries) if key not in _TASK_CONFIG_FIELDS["algorithm"]}
            for key, value in native.items():
                owner, field = bindings.get(key, ("algorithm", key))
                if owner not in ("algorithm", "actor", "world_model", "optim", "replay"):
                    raise ValueError(f"Misplaced algorithm field {key}")
                group(owner, {field: value})
        if section not in _TASK_CONFIG_FIELDS or set(entries) - _TASK_CONFIG_FIELDS[section]:
            raise ValueError(f"Unknown or misplaced fields in {section}")
        for key, value in entries.items():
            action = options[key]
            if isinstance(action, argparse.BooleanOptionalAction):
                valid = type(value) is bool
            elif action.nargs == "+":
                valid = isinstance(value, list) and value and all(isinstance(x, str) for x in value)
            else:
                valid = type(value) is (int if action.type is int else str)
            if not valid or (action.choices and value not in action.choices):
                raise ValueError(f"Invalid value for {key}")
            values[key] = Path(value) if action.type is Path else value
    validation = RunnerCfg()
    update_learning(validation, learning)
    for key in values:
        group_name, native = bindings.get(key, (None, key))
        if native in learning.get(group_name, {}):
            raise ValueError(f"Duplicate learning setting {key}")
    return values, learning


@dataclass
class TaskCfg:
    robot_name: str = "g1"
    goal_joint_names: tuple | None = None
    tracked_body_names: tuple | None = None
    actuator_type: str = "delayed_pd"
    max_delay: int = 4
    self_collisions: bool = True
    newton_velocity_limits: bool = False


@dataclass(kw_only=True)
class TrackingContractCfg(TaskCfg):
    term_height: float
    term_tilt: float
    hist: int
    goal_frames: int
    goal_mode: str
    recovery_enabled: bool
    actor_relative_orientation: bool
    wm_target_mode: str
    perception: bool = False


@dataclass(frozen=True)
class DataCfg:
    motion_file: str = ""
    urdf: str | None = None
    robot_usd: str | None = None
    data_root: Path | None = None
    clip_limit: int = 0


@dataclass(frozen=True)
class ExecutionCfg:
    backend: str
    small_model: bool
    mode: str = "check"
    training_execution: str = "grouped"
    kinematics_execution: str = "reference"
    fk_chunk_size: int = 4096
    evaluation_execution: str = "grouped"
    evaluation_profile: str = "strict"

    def __post_init__(self):
        if self.training_execution != "grouped" or self.evaluation_execution != "grouped":
            raise ValueError("Actuator execution supports only grouped")


@dataclass
class RunConfig:
    task: TaskCfg
    runner: RunnerCfg
    data: DataCfg
    execution: ExecutionCfg
    relocated_assets: frozenset[str] = frozenset()
    mdp: MdpCfg = DEFAULT_MDP_CFG
    perception: object | None = None

    def checkpoint_config(self):
        record = checkpoint_record(self.runner)
        asset_fields = {key: getattr(self.data, key) for key in ("motion_file", "urdf", "robot_usd")}
        thresholds = {key: getattr(self.mdp.reward, key) for key in THRESHOLDS}
        for key, value in {**asdict(self.task), **thresholds, **asset_fields}.items():
            if key in self.relocated_assets or (key in record and record[key] != value):
                record[key] = value
        return record

    def contract_settings(self):
        alg = self.runner.algorithm
        return TrackingContractCfg(
            **asdict(self.task),
            term_height=self.mdp.reward.term_height,
            term_tilt=self.mdp.reward.term_tilt,
            hist=alg.hist,
            goal_frames=alg.goal_frames,
            goal_mode=alg.goal_mode,
            recovery_enabled=alg.recovery_enabled,
            actor_relative_orientation=self.runner.actor.use_relative_orientation,
            wm_target_mode=self.runner.world_model.target_mode,
            perception=bool(self.perception and self.perception.perception),
        )


def checkpoint_runtime(checkpoint, device):
    checkpoint = Checkpointer.load(checkpoint)
    runner = deepcopy(checkpoint.runner_cfg)
    runner.device = device
    backend = resolve_backend(None, checkpoint)
    data = DataCfg(
        **{
            key: checkpoint["config"][key]
            for key in ("urdf", "robot_usd", "motion_file")
            if key in checkpoint["config"]
        }
    )
    return RunConfig(
        checkpoint_task(checkpoint),
        runner,
        data,
        ExecutionCfg(backend, checkpoint.get("provenance", {}).get("small_model", False)),
        mdp=checkpoint_mdp(checkpoint),
    )


def checkpoint_task(checkpoint, effective=None):
    checkpoint = Checkpointer.load(checkpoint)
    if effective is None:
        effective, _ = restore_run_config(checkpoint, {})
    return TaskCfg(**{f.name: checkpoint.settings[f.name] for f in fields(TaskCfg)})


def resolve_run(args, locations, checkpoint=None, *, weights_checkpoint=None):
    checkpoint = Checkpointer.load(checkpoint) if checkpoint is not None else None
    weights_checkpoint = Checkpointer.load(weights_checkpoint) if weights_checkpoint is not None else None
    source = checkpoint if checkpoint is not None else weights_checkpoint
    base = checkpoint_mdp(source) if source is not None else DEFAULT_MDP_CFG
    mdp = update_mdp(base, getattr(args, "mdp_overrides", {}))
    if source is not None and mdp != base:
        raise ValueError("Requested mdp settings differ from checkpoint")
    backend = resolve_backend(args.backend, checkpoint)
    if args.newton_velocity_limits and backend != "newton":
        raise ValueError("--newton-velocity-limits requires --backend newton")
    bindings = {
        key: (group, name) for group, group_fields in config_bindings(RunnerCfg()) for name, key in group_fields.items()
    }
    names = bindings.keys() | {f.name for f in fields(TaskCfg)}
    overrides = {
        key: value
        for key, value in vars(args).items()
        if key in names
        and key not in locations
        and key not in ("motion_file", "robot_usd", "urdf")
        and value is not None
    }
    if checkpoint is not None:
        effective, small = restore_run_config(checkpoint, {**overrides, **locations}, small_model=args.small_model)
        runner = deepcopy(checkpoint.runner_cfg)
        runner.device = locations["device"]
        if args.mode == "train" and (args.iterations is None or args.iterations <= checkpoint["iteration"]):
            raise ValueError("Resume requires --iterations greater than the saved iteration")
        if args.robot != effective["robot_name"]:
            raise ValueError("Requested robot differs from checkpoint")
        task = checkpoint_task(checkpoint, effective)
        for key in ("iterations", "save_every", "log_every", "log_dir"):
            if key in effective:
                setattr(runner, key, effective[key])
        if getattr(args, "actor_recompute", None) is not None:
            update_learning(runner, {"algorithm": {"actor_recompute": args.actor_recompute}})
        if getattr(args, "grad_check", None) is not None:
            update_learning(runner, {"optim": {"grad_check": args.grad_check}})
        if getattr(args, "cuda_graph", None) is not None:
            update_learning(runner, {"algorithm": {"cuda_graph": bool(args.cuda_graph)}})

        candidate = deepcopy(runner)
        update_learning(candidate, args.learning)
        for key, value in overrides.items():
            group, field = bindings.get(key, (None, None))
            if group:
                update_learning(candidate, {group: {field: value}})
        if candidate != runner:
            raise ValueError("learning settings differ from checkpoint")
    else:
        small = bool(args.small_model)
        runner = RunnerCfg(
            device=locations["device"],
            log_dir=locations["log_dir"],
            iterations=10,
            save_every=10,
            log_every=1,
            eval_every=0,
        )
        runner.world_model = replace(
            runner.world_model,
            hidden_dims=(1024, 1024, 1024),
            target_mode="semi_implicit",
            rotation_mode="so3",
        )
        runner.algorithm = replace(
            runner.algorithm,
            recovery_enabled=True,
            num_envs=64,
            wm_batches=5,
            policy_batch_size=2048,
            policy_ema=0.995,
            wm_mirror=0.5,
            cuda_graph=True,
            optim=replace(
                runner.algorithm.optim,
                lr=4e-4,
                grad_check="device",
                actor_opt="muon",
                world_model_opt="muon",
                pi_lr_mult=2.0,
                lr_decay_ret=0.70,
                lr_decay_by=1400,
                cot_clip=3.0,
            ),
        )
        if small:
            runner.actor = replace(runner.actor, hidden_dims=(64, 64))
            runner.world_model = replace(runner.world_model, hidden_dims=(64, 64))
            runner.replay = replace(runner.replay, buffer_steps=64, warmup_steps=16)
            runner.algorithm = replace(
                runner.algorithm,
                horizon=8,
                wm_batches=1,
                wm_batch_size=32,
                policy_batch_size=32,
                critic_epochs=1,
                critic_minibatches=1,
                cuda_graph=False,
            )
        task = TaskCfg(
            robot_name=args.robot,
            max_delay=0 if args.actuator_type == "implicit" else 4,
            newton_velocity_limits=backend == "newton",
        )
        extra_learning: dict[str, dict] = {}
        if getattr(args, "wm_hidden", None):
            widths = tuple(int(x.strip()) for x in args.wm_hidden.split(",") if x.strip())
            extra_learning.setdefault("world_model", {})["hidden_dims"] = widths
        if getattr(args, "wm_rotation_mode", None) is not None:
            extra_learning.setdefault("world_model", {})["rotation_mode"] = args.wm_rotation_mode
        if getattr(args, "grad_check", None) is not None:
            extra_learning.setdefault("optim", {})["grad_check"] = args.grad_check
        if getattr(args, "policy_ema", None) is not None:
            extra_learning.setdefault("algorithm", {})["policy_ema"] = float(args.policy_ema)
        if getattr(args, "wm_mirror", None) is not None:
            extra_learning.setdefault("algorithm", {})["wm_mirror"] = float(args.wm_mirror)
        if getattr(args, "pi_opt", None) is not None:
            extra_learning.setdefault("optim", {})["actor_opt"] = args.pi_opt
        if getattr(args, "wm_opt", None) is not None:
            extra_learning.setdefault("optim", {})["world_model_opt"] = args.wm_opt
        if getattr(args, "pi_lr_mult", None) is not None:
            extra_learning.setdefault("optim", {})["pi_lr_mult"] = float(args.pi_lr_mult)
        if getattr(args, "lr_decay_ret", None) is not None:
            extra_learning.setdefault("optim", {})["lr_decay_ret"] = float(args.lr_decay_ret)
        if getattr(args, "lr_decay_len", None) is not None:
            extra_learning.setdefault("optim", {})["lr_decay_len"] = int(args.lr_decay_len)
        if getattr(args, "lr_decay_by", None) is not None:
            extra_learning.setdefault("optim", {})["lr_decay_by"] = int(args.lr_decay_by)
        if getattr(args, "cot_clip", None) is not None:
            extra_learning.setdefault("optim", {})["cot_clip"] = float(args.cot_clip)
        if getattr(args, "pi_ref_skip", None) is not None:
            extra_learning.setdefault("actor", {})["ref_skip"] = bool(args.pi_ref_skip)
        if getattr(args, "cuda_graph", None) is not None:
            extra_learning.setdefault("algorithm", {})["cuda_graph"] = bool(args.cuda_graph)
        update_learning(runner, args.learning)
        if extra_learning:
            update_learning(runner, extra_learning)
        for key, value in overrides.items():
            if hasattr(task, key):
                setattr(task, key, value)
                continue
            group, name = bindings[key]
            if group:
                update_learning(runner, {group: {name: value}})
            else:
                setattr(runner, name, value)
        if args.save_every is None:
            runner.save_every = runner.iterations
    validate_learning(runner)
    if type(task.max_delay) is not int or task.max_delay < 0 or (task.actuator_type == "implicit" and task.max_delay):
        raise ValueError("Invalid actuator delay")
    paths = {**(checkpoint["config"] if checkpoint else {}), **locations}
    data = DataCfg(
        data_root=args.data_root,
        clip_limit=args.clip_limit,
        **{key: paths[key] for key in ("motion_file", "urdf", "robot_usd") if key in paths},
    )
    execution = ExecutionCfg(
        backend,
        small,
        **{f.name: getattr(args, f.name) for f in fields(ExecutionCfg) if f.name not in ("backend", "small_model")},
    )
    return RunConfig(task, runner, data, execution, frozenset(locations) & {"urdf", "robot_usd", "motion_file"}, mdp)
