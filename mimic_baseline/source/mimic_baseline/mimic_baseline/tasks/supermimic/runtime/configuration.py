"""Restore the original Trainer configuration without silently changing a run."""


def restore_run_config(checkpoint, overrides, *, small_model=None):
    config = dict(checkpoint["config"])
    robot = config.get("robot_name", "")
    if checkpoint.get("format") != "supermimic-" + robot.replace("_", "-") + "-v1":
        raise ValueError("Expected an original ManagerBased checkpoint")
    config.setdefault("newton_velocity_limits", False)
    config.setdefault("recovery_enabled", False)
    config.setdefault("self_collisions", checkpoint.get("provenance", {}).get("backend", "ovphysx") != "newton")
    if config.get("perception", False):
        raise ValueError("Expected proprioceptive configuration")
    saved_small = bool(checkpoint.get("provenance", {}).get("small_model", False))
    if small_model is not None and small_model != saved_small:
        raise ValueError("small_model differs from checkpoint architecture")
    relocatable = {"iterations", "log_dir", "device", "urdf", "robot_usd", "motion_file", "save_every", "log_every"}
    for name, value in overrides.items():
        if name not in relocatable and value != config.get(name):
            raise ValueError(f"{name} differs from checkpoint; resume preserves training settings")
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


def build_g1_models(cfg, *, small_model=False):
    """Construct the original networks, including recovery's privileged clock."""
    from ..contracts.layouts import TaskLayout
    return build_models(cfg, layout=TaskLayout(29, tuple(range(29)), 14), small_model=small_model)


def robot_contract(spec, layout, *, config=None, control=None):
    result = {'version': 1, 'robot': spec.signature(), 'layout': layout.signature()}
    if config is not None:
        result['execution'] = execution_contract(config)
        if control is not None:
            result['execution']['control'] = control
    return result


def _controller_identity(name):
    # The G1 name is a retained alias; grouped PD preserves that same control ABI.
    aliases = {
        "mimic_baseline.tasks.supermimic.envs.actuators.G1DelayedPDActuator",
        "mimic_baseline.tasks.supermimic.envs.grouped_actuators.GroupedDelayedPD",
    }
    if name in aliases:
        return "mimic_baseline.tasks.supermimic.envs.actuators.ResetSafeDelayedPDActuator"
    return name


def _canonical_control(control):
    if control is None:
        return None
    from copy import deepcopy
    result = deepcopy(control)
    for row in result.get("joint_controller_parameters", []):
        if "controller" in row:
            row["controller"] = _controller_identity(row["controller"])
    return result


def validate_robot_contract(checkpoint, spec, layout, *, config=None, control=None, allow_unbound_control=False, evaluation_profile=None, weights_only=False):
    expected = robot_contract(spec, layout)
    saved = checkpoint.get('robot_contract')
    enabled = bool(getattr(config, 'newton_velocity_limits', False))
    if enabled and not weights_only and (saved is None or 'execution' not in saved):
        raise ValueError('Checkpoint lacks a velocity-policy execution contract')
    if saved is not None:
        saved = dict(saved)
        execution = saved.pop('execution', None)
        if saved != expected:
            raise ValueError('Robot/task contract differs from checkpoint (identity, order or layout)')
        if execution is not None:
            if config is None:
                raise ValueError('Execution contract requires resolved configuration')
            stored = dict(execution)
            saved_control = _canonical_control(stored.pop('control', None))
            control = _canonical_control(control)
            current = execution_contract(config)
            if weights_only:
                stored.pop('newton_velocity_limits', None)
                current.pop('newton_velocity_limits', None)
                if saved_control is not None:
                    saved_control = dict(saved_control)
                    saved_control.pop('newton_velocity_limits', None)
                if control is not None:
                    control = dict(control)
                    control.pop('newton_velocity_limits', None)
            if stored != current:
                raise ValueError('Execution contract differs from checkpoint')
            if saved_control is not None:
                if control is None and not allow_unbound_control:
                    raise ValueError('Control contract requires native binding')
                if evaluation_profile == "full_clean":
                    from copy import deepcopy
                    saved_control = deepcopy(saved_control)
                    for row in saved_control.get("joint_controller_parameters", []):
                        for key in ("min_delay", "max_delay"):
                            if row.get(key) is not None:
                                row[key] = 0
                if control is not None and saved_control != control:
                    raise ValueError('Control contract differs from checkpoint')
        return
    # Historical formats have a known schema; never infer identity from width.
    from types import SimpleNamespace
    from ..robots.registry import get_robot
    from ..contracts.layouts import TaskLayout
    config = checkpoint.get('config', {})
    name = config.get('robot_name')
    if name not in ('g1', 'rx_p2') or checkpoint.get('format') != 'supermimic-' + name.replace('_', '-') + '-v1':
        raise ValueError('Checkpoint lacks a supported explicit robot/task contract')
    legacy = get_robot(name).specification(SimpleNamespace(**config))
    legacy_layout = TaskLayout(len(legacy.joint_names), legacy.action_indices, len(legacy.tracked_body_names))
    if expected != robot_contract(legacy, legacy_layout):
        raise ValueError('Legacy checkpoint robot/task contract differs')


def build_models(cfg, *, layout, small_model=False):
    from ..learning.models import WorldModel, Policy, Critic
    kwargs = {'hidden': (64, 64)} if small_model else {}
    wm = WorldModel(target_mode=cfg.wm_target_mode, layout=layout,
                    recovery_enabled=cfg.recovery_enabled, **kwargs).to(cfg.device)
    goal = layout.goal_width(getattr(cfg, 'goal_mode', 'reference')) * cfg.goal_frames
    policy = Policy(layout.obs_dim, goal, hist=cfg.hist, layout=layout,
                    actor_relative_orientation=cfg.actor_relative_orientation, **kwargs).to(cfg.device)
    critic = Critic(layout.critic_dim + goal + int(cfg.recovery_enabled)).to(cfg.device)
    return wm, policy, critic


def resolve_inputs(args):
    from pathlib import Path
    from ..robots.registry import get_robot, _resolve
    if args.motion_file:
        if not args.robot_urdf or not args.robot_usd:
            raise ValueError('Explicit motions require --robot-urdf and --robot-usd')
        return [Path(args.motion_file)], Path(args.robot_urdf), Path(args.robot_usd)
    preset = get_robot(args.robot)
    if preset.data_factory is None:
        raise ValueError('This robot requires explicit normalized NPZ/YAML motions and asset paths')
    return _resolve(preset.data_factory)(args)


def validate_mdp_contract(mdp, motion):
    """An injected analytic model must use the catalog's ordered coordinates."""
    if mdp.kin.spec != motion.kin.spec or mdp.layout != motion.layout:
        raise ValueError("Injected MDP robot/task contract differs from motion")

def validate_prepared_inputs(args, paths, urdf, usd):
    """Validate normalized data with the same FK/schema as execution, on CPU.

    Asset existence is a preflight; native asset loading remains the simulator's
    responsibility. Explicit normalized input is never called a conversion.
    """
    from pathlib import Path
    from xml.etree.ElementTree import ParseError
    from ..data.motion import MotionLib
    from ..robots.registry import get_robot
    for value in (urdf, usd):
        path = Path(value)
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing or empty robot asset: {path}")
    if args.motion_file and Path(args.motion_file).suffix.lower() not in (".npz", ".yaml", ".yml"):
        raise ValueError("Explicit motion must be normalized NPZ or motion-group YAML")
    try:
        kin = get_robot(args.robot).kinematics(urdf, "cpu", cfg=args)
    except ParseError as error:
        raise ValueError(f"Invalid robot URDF: {urdf}") from error
    motion = (MotionLib.from_yaml(paths[0], kin, "cpu") if args.motion_file
              else MotionLib(paths, kin, "cpu"))
    return {"operation": "validated" if args.motion_file else "converted",
            "validated_clips": len(motion.paths),
            "converted_clips": 0 if args.motion_file else len(motion.paths)}

# Sections constrain responsibility without introducing another config framework.
_TASK_CONFIG_FIELDS = {
    "robot": {"robot", "robot_urdf", "robot_usd", "actuator_type", "max_delay"},
    "data": {"data_root", "motion_file", "clip_limit"},
    "task": {"goal_joint_names", "tracked_body_names", "recovery_enabled", "goal_mode"},
    "algorithm": {"buffer_steps", "wm_batch", "wm_batches", "policy_batch", "horizon",
                  "warmup_steps", "critic_epochs", "critic_minibatches"},
    "execution": {"mode", "backend", "num_envs", "iterations", "log_dir", "resume",
                  "small_model", "init_weights", "save_every", "log_every", "kinematics_execution",
                  "training_execution", "fk_chunk_size", "newton_velocity_limits"},
    "evaluation": {"evaluation_profile", "evaluation_execution"},
}


def task_config_arguments(path):
    """Translate sectioned JSON to the existing CLI; explicit CLI flags win."""
    import json
    from pathlib import Path
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict) or set(payload) - set(_TASK_CONFIG_FIELDS):
        raise ValueError("Unknown task configuration section")
    result = []
    aliases = {"recovery_enabled": "recovery", "goal_joint_names": "goal-joints",
               "tracked_body_names": "tracked-bodies"}
    for section, values in payload.items():
        if not isinstance(values, dict) or set(values) - _TASK_CONFIG_FIELDS[section]:
            raise ValueError(f"Unknown or misplaced fields in {section}")
        for key, value in values.items():
            flag = aliases.get(key, key.replace("_", "-"))
            if key in ("recovery_enabled", "small_model", "newton_velocity_limits"):
                if not isinstance(value, bool):
                    raise ValueError(f"{key} must be a JSON boolean")
                result.append("--" + ("" if value else "no-") + flag)
            else:
                if value is None or isinstance(value, (dict, bool)):
                    raise ValueError(f"Invalid value for {key}")
                items = value if isinstance(value, list) else [value]
                if not items or any(isinstance(x, (list, dict, bool)) or x is None for x in items):
                    raise ValueError(f"Invalid value for {key}")
                result.extend(["--" + flag, *(str(x) for x in items)])
    return result

_EXECUTION_FIELDS = ("hist", "goal_frames", "goal_mode", "wm_target_mode",
    "actor_relative_orientation", "recovery_enabled", "actuator_type", "max_delay",
    "self_collisions", "perception")

def execution_contract(config):
    result = {"task_version": 1, "control_version": 1,
            "physics_dt": .005, "control_dt": .02,
            "action_semantics": "default_q + calibration + action_scale * action; fixed servos override calibration",
            "settings": {key: getattr(config, key) for key in _EXECUTION_FIELDS}}
    if getattr(config, "newton_velocity_limits", False):
        result["newton_velocity_limits"] = {"version":1,"stage":"after_velocity_before_position"}
    return result

def control_signature(env):
    """Nominal controller ABI, resolved by joint name outside every hot path."""
    import re
    spec=env.mdp.kin.spec
    aliases = {
        "stiffness": ("stiffness",), "damping": ("damping",), "armature": ("armature",),
        "actuator_effort_limit": ("actuator_effort_limit", "effort_limit"),
        "actuator_velocity_limit": ("actuator_velocity_limit", "velocity_limit"),
        "joint_effort_limit": ("joint_effort_limit", "effort_limit_sim"),
        "joint_velocity_limit": ("joint_velocity_limit", "velocity_limit_sim"),
        "static_friction": ("static_friction", "friction"),
        "dynamic_friction": ("dynamic_friction",), "viscous_friction": ("viscous_friction",),
        "min_delay": ("min_delay",), "max_delay": ("max_delay",),
    }
    rows=[]
    for name in spec.joint_names:
        matches=[a for a in env.cfg.scene.robot.actuators.values()
                 if any(re.fullmatch(pattern,name) for pattern in a.joint_names_expr)]
        if len(matches)!=1:
            raise ValueError(f"Expected one controller for {name}")
        values={}
        cls = getattr(matches[0], "class_type", None)
        kind = f"{cls.__module__}.{cls.__qualname__}" if isinstance(cls, type) else str(cls)
        values["controller"] = _controller_identity(kind)
        for key, alternatives in aliases.items():
            value = next((getattr(matches[0], name) for name in alternatives
                          if getattr(matches[0], name, None) is not None), None)
            if isinstance(value,dict):
                candidates=[v for pattern,v in value.items() if re.fullmatch(pattern,name)]
                if len(candidates)!=1:
                    raise ValueError(f"Ambiguous {key} for {name}")
                value=candidates[0]
            values[key]=value
        rows.append(values)
    result = {"default_q":env.default_q.detach().cpu().tolist(),
            "action_scale":env.action_scale.detach().cpu().tolist(),
            "joint_controller_parameters":rows}
    if getattr(env.cfg, "backend", None) == "newton" and getattr(env.cfg, "newton_velocity_limits", False):
        from isaaclab_newton.physics.newton_manager import NewtonManager
        policy = NewtonManager._solver.velocity_limit_policy
        roots = policy["root_limits"]
        if roots and any(row != roots[0] for row in roots):
            raise ValueError("Per-world root velocity limits cannot share a checkpoint contract")
        joint_ids = env.command_manager.get_term("motion").joint_ids
        bounds = env.scene["robot"].data.joint_vel_limits.torch[:, joint_ids]
        if not (bounds == bounds[:1]).all():
            raise ValueError("Per-world joint velocity limits cannot share a checkpoint contract")
        result["newton_velocity_limits"] = {
            "version":policy["version"], "root_units":policy["root_units"],
            "root_limits":roots[0] if roots else [],
            "joint_limits":bounds[0].detach().cpu().tolist(),
        }
    return result

def input_provenance(motion, urdf, usd):
    """Content identity is evidence, separate from checkpoint compatibility."""
    import hashlib
    import json
    import subprocess
    from pathlib import Path
    import numpy as np
    def digest(path):
        h=hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024*1024),b""): h.update(block)
        return h.hexdigest()
    motions=[]
    for i,path in enumerate(motion.paths):
        with np.load(path,allow_pickle=False) as data:
            row={"name":motion.names[i],"sha256":digest(path),
                 "normalized_fps":50,"original_frames":int(motion.original_clip_len[i]),
                 "training_frames":int(motion.clip_len[i]),
                 "original_endpoint_seconds":(int(motion.original_clip_len[i])-1)*.02,
                 "joint_names":data["joint_names"].tolist(),"body_names":data["body_names"].tolist(),
                 "quaternion_order":str(data["quaternion_order"]) if "quaternion_order" in data else "wxyz (legacy default)"}
            for key in ("source_sha256","conversion_contract","source_fps","coordinate_convention"):
                if key in data: row[key]=str(data[key])
        motions.append(row)
    package=Path(__file__).resolve().parents[1]
    code={str(p.relative_to(package)):digest(p) for p in sorted(package.rglob("*.py"))}
    assets={"urdf":digest(urdf),"usd":digest(usd)}
    for path in sorted(Path(usd).parent.rglob("*")):
        if path.is_file() and path.suffix.lower() in (".usd",".usda",".usdc",".png",".jpg"):
            assets[str(path.relative_to(Path(usd).parent))]=digest(path)
    return {"format":"normalized_npz_v1","coordinates":"world +Z up, +X forward; metres/radians/seconds",
        "resampling":"adapter-defined; normalized samples 50 Hz",
        "padding":"repeat final pose to 25-transition bins; padding velocities zero; evaluation uses original endpoints",
        "motions":motions,"assets_sha256":assets,"execution_code_sha256":hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest(),
        "converter_sha256":code.get("data/lafan1.py")}
