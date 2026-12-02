"""Restore the original Trainer configuration without silently changing a run."""


def restore_run_config(checkpoint, overrides, *, small_model=None):
    config = dict(checkpoint["config"])
    robot = config.get("robot_name", "")
    if checkpoint.get("format") != "supermimic-" + robot.replace("_", "-") + "-v1":
        raise ValueError("Expected an original ManagerBased checkpoint")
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


def robot_contract(spec, layout):
    return {'version': 1, 'robot': spec.signature(), 'layout': layout.signature()}


def validate_robot_contract(checkpoint, spec, layout):
    expected = robot_contract(spec, layout)
    saved = checkpoint.get('robot_contract')
    if saved is not None:
        if saved != expected:
            raise ValueError('Robot/task contract differs from checkpoint (identity, order or layout)')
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
