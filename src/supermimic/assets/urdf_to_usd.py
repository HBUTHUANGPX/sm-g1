"""Convert a local URDF with the installed standalone Isaac importer.

Writes a new independent USD directory; never overwrites an existing destination.
The conversion manifest is provenance, not a physical-equivalence certificate.
Audit imported transforms, inertia, limits and collision semantics before use.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_conversion(urdf, output_dir, *, self_collisions=False):
    urdf = Path(urdf).expanduser().resolve(strict=True)
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite conversion destination: {output_dir}")
    root = ET.parse(urdf).getroot()
    if root.tag != "robot":
        raise ValueError("Expected a URDF robot document")
    inputs = {urdf}
    for mesh in root.iter("mesh"):
        name = mesh.get("filename", "")
        if not name or "://" in name:
            raise ValueError("Use explicit local mesh paths; resolve package/remote URIs first")
        path = (urdf.parent / name).resolve(strict=True)
        if not path.is_file():
            raise FileNotFoundError(path)
        inputs.add(path)
    settings = dict(
        urdf_path=str(urdf), usd_path=str(output_dir),
        merge_fixed_joints=False, merge_mesh=False,
        collision_from_visuals=False, collision_type="Convex Hull",
        allow_self_collision=bool(self_collisions), fix_base=False,
        link_density=None, joint_drive_type=None, joint_target_type=None,
        override_joint_stiffness=None, override_joint_damping=None,
        run_asset_transformer=True, run_multi_physics_conversion=True,
    )
    return settings, {str(p): _hash(p) for p in sorted(inputs)}


def convert(urdf, output_dir, *, self_collisions=False):
    settings, inputs = prepare_conversion(urdf, output_dir, self_collisions=self_collisions)
    import isaacsim.asset.importer.utils.impl as utils
    from pxr import Plug, UsdUtils
    Plug.Registry().RegisterPlugins(os.path.join(os.path.dirname(utils.__file__), "schemas"))
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig

    URDFImporter(URDFImporterConfig(**settings)).import_urdf()
    for name, digest in inputs.items():
        if _hash(name) != digest:
            raise ValueError(f"Source changed during conversion: {name}")
    output = Path(settings["usd_path"])
    roots = sorted(output.glob("*/*.usda"))
    if len(roots) != 1:
        raise ValueError(f"Expected one converted root USD, found {len(roots)}")
    unresolved = UsdUtils.ComputeAllDependencies(str(roots[0]))[2]
    if unresolved:
        raise ValueError(f"Unresolved USD dependencies: {unresolved}")
    result = {
        "root_usd": str(roots[0]), "source_sha256": inputs,
        "settings": settings, "unresolved_dependencies": [],
        "converter_sha256": _hash(__file__),
        "runtime_packages": {
            d.metadata["Name"]: d.version
            for d in importlib.metadata.distributions()
            if d.metadata["Name"].lower().startswith(("isaacsim", "usd", "newton"))
        },
        "output_sha256": {
            str(p.relative_to(output)): _hash(p)
            for p in sorted(output.rglob("*")) if p.is_file()
        },
        "physical_equivalence_validated": False,
        "collision_note": "Authored collision geometry only; mesh convex hull approximation is explicit.",
    }
    (output / "conversion-manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", default="g1", help="Robot preset for documentation; explicit URDF is authoritative")
    parser.add_argument("--urdf", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--self-collisions", action="store_true")
    args = parser.parse_args(argv)
    result = convert(args.urdf, args.output_dir, self_collisions=args.self_collisions)
    print(json.dumps({"root_usd": result["root_usd"], "physical_equivalence_validated": False}))


if __name__ == "__main__":
    main()
