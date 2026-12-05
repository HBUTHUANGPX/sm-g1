"""Compile an explicit robot URDF to an MJCF with its free-floating root (same kinematics and inertias)."""

import argparse
import os
import re
import sys
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        required=True,
                        help="Explicit private asset directory")
    parser.add_argument("--robot", default="g1")
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import mujoco

    from supermimic.robots.registry import get_robot
    preset = get_robot(args.robot)
    locations = preset.resources(args.data_root) if not (args.urdf and args.output) else {}
    src = str(args.urdf or locations["urdf"])
    root = Path(src).parent
    tmp = str(root / ("_conversion_" + Path(src).name))
    out = str(args.output or locations["mjcf"])
    root_body = preset.specification().root_body_name

    text = open(src).read()
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    # keep every link as its own body so the tracked link frames exist, and keep visuals for rendering
    text = re.sub(
        r"<mujoco>.*?</mujoco>",
        '<mujoco><compiler meshdir="." balanceinertia="true" discardvisual="false" fusestatic="false" strippath="false"/></mujoco>',
        text,
        flags=re.S,
    )
    open(tmp, "w").write(text)
    model = mujoco.MjModel.from_xml_path(tmp)
    mujoco.mj_saveLastXML(out, model)
    os.remove(tmp)

    xml = open(out).read()
    # free-floating pelvis
    xml = re.sub(rf'(<body name="{re.escape(root_body)}"[^>]*>)', r'\1\n      <freejoint name="floating_base_joint"/>', xml, count=1)
    if f'<body name="{root_body}"' not in xml:
        # URDF root link becomes worldbody children; wrap them in a pelvis body
        sys.exit("Root body not found; inspect " + out)
    open(out, "w").write(xml)
    m2 = mujoco.MjModel.from_xml_path(out)
    print("nq", m2.nq, "nv", m2.nv, "nbody", m2.nbody, "ngeom", m2.ngeom, "mass", m2.body_mass.sum())
    print([m2.joint(i).name for i in range(m2.njnt)])


if __name__ == "__main__":
    main()
