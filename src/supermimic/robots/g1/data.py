"""G1 asset locations and the fixed forty-clip source preset."""
from pathlib import Path

from supermimic.data.converters.lafan1 import catalog_steps, convert_clip, ensure_clip
from supermimic.robots.g1.specification import robot_spec


def resources(data_root):
    data = Path(data_root)
    return dict(urdf=data / "g1_description/g1_29dof_rev_1_0.urdf",
                mjcf=data / "g1_description/g1_29dof.xml",
                usd=data / "g1_usd/g1_29dof/g1_29dof.usda",
                usd_directory=data / "g1_usd",
                source_directory=data / "lafan1_g1",
                normalized_directory=data / "lafan1_manager_npz")


def source_steps(data_root, spec):
    return catalog_steps(resources(data_root)["source_directory"], spec, expected_count=40)


def prepare_inputs(args):
    locations = resources(args.data_root.resolve())
    sources = sorted(locations["source_directory"].glob("*.csv"))
    if args.clip_limit:
        sources = sources[:args.clip_limit]
    if not sources:
        raise ValueError("No LAFAN1 G1 CSV files")
    paths = []
    for source in sources:
        target = locations["normalized_directory"] / (source.stem + ".npz")
        (convert_clip if args.mode == "prepare" else ensure_clip)(source, target, spec=robot_spec())
        paths.append(target)
    return paths, locations["urdf"], locations["usd"]
