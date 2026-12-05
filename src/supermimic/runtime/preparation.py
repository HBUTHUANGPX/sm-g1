"""Resolve and validate inputs before simulation."""

from pathlib import Path
from xml.etree.ElementTree import ParseError


def resolve_inputs(args):

    from supermimic.robots.registry import _resolve, get_robot

    if args.motion_file:
        if not args.robot_urdf or not args.robot_usd:
            raise ValueError("Explicit motions require --robot-urdf and --robot-usd")
        return [Path(args.motion_file)], Path(args.robot_urdf), Path(args.robot_usd)
    preset = get_robot(args.robot)
    if preset.data_factory is None:
        raise ValueError("This robot requires explicit normalized NPZ/YAML motions and asset paths")
    if getattr(args, "dry_run", False):
        locations = preset.resources(args.data_root)
        paths = sorted(locations["normalized_directory"].glob("*.npz"))
        if not paths:
            raise ValueError("Prepared normalized motion missing; run train --mode prepare first")
        urdf, usd = locations["urdf"], locations["usd"]
    else:
        paths, urdf, usd = _resolve(preset.data_factory)(args)
    return paths, Path(args.robot_urdf or urdf), Path(args.robot_usd or usd)


def validate_mdp_contract(mdp, motion):
    """An injected analytic model must use the catalog's ordered coordinates."""
    if mdp.kin.spec != motion.kin.spec or mdp.layout != motion.layout:
        raise ValueError("Injected MDP robot/task contract differs from motion")


def validate_prepared_inputs(args, paths, urdf, usd):
    """Validate normalized data with the same FK/schema as execution, on CPU.

    Asset existence is a preflight; native asset loading remains the simulator's
    responsibility. Explicit normalized input is never called a conversion.
    """

    from supermimic.data.motion import MotionLib
    from supermimic.robots.registry import get_robot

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
    motion = MotionLib.from_yaml(paths[0], kin, "cpu") if args.motion_file else MotionLib(paths, kin, "cpu")
    return {
        "operation": "validated" if args.motion_file else "converted",
        "validated_clips": len(motion.paths),
        "converted_clips": 0 if args.motion_file else len(motion.paths),
    }
