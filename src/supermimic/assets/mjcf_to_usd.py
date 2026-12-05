"""Convert an explicit robot MJCF to USD with the standalone Isaac Sim MJCF importer (no Kit)."""
import argparse
import os
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        required=True,
                        help="Explicit private asset directory")
    parser.add_argument("--robot", default="g1")
    parser.add_argument("--mjcf", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def conversion_paths(args):
    from supermimic.robots.registry import get_robot

    locations = get_robot(args.robot).resources(args.data_root) if not args.mjcf else {}
    source = Path(args.mjcf or locations["mjcf"])
    output = args.output or locations.get("usd_directory", source.parent / "usd")
    return source, Path(output)


def main(argv=None):
    args = parse_args(argv)
    import isaacsim.asset.importer.utils.impl as _iu
    from pxr import Plug

    Plug.Registry().RegisterPlugins(os.path.join(os.path.dirname(_iu.__file__), "schemas"))
    from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

    source, output = conversion_paths(args)
    src, dst = str(source), str(output)
    cfg = MJCFImporterConfig(mjcf_path=os.path.normpath(src), usd_path=os.path.normpath(dst))
    print(MJCFImporter(cfg).import_mjcf())


if __name__ == "__main__":
    main()
