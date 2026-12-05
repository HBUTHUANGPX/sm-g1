"""Public primitive morphology for native integration, not a real robot policy.

Five state joints, four non-prefix policy actions, and one fixed position servo.
All lengths/metres, angles/radians, world Z up and forward X. No private assets.
"""

import os
from pathlib import Path

from supermimic.contracts.robot import RobotSpec
from supermimic.robots.registry import RobotPreset as RobotPreset

JOINTS = ("br_joint", "fl_joint", "mast_joint", "fr_joint", "bl_joint")
ACTIONS = ("fr_joint", "br_joint", "bl_joint", "fl_joint")
SOURCE_ORDER = ("mast_joint", "bl_joint", "fr_joint", "fl_joint", "br_joint")
URDF_ORDER = ("fl", "fr", "bl", "br", "mast")
SIM_ORDER = ("br", "fl", "mast", "bl", "fr")
OFFSETS = {
    "fl": (0.15, 0.12, -0.05),
    "fr": (0.15, -0.12, -0.05),
    "bl": (-0.15, 0.12, -0.05),
    "br": (-0.15, -0.12, -0.05),
    "mast": (0, 0, 0.08),
}


def configured_spec(cfg=None):
    return RobotSpec(
        "synthetic_five",
        JOINTS,
        ACTIONS,
        "root",
        ("br", "root", "mast", "fl", "bl", "fr"),
        fixed_joint_positions=(("mast_joint", 0.2),),
        recovery_anchor="root",
        recovery_feet=("bl", "br"),
        recovery_hands=("fl", "fr"),
        recovery_required_bodies=("mast",),
    )


def write_inputs(directory):
    import numpy as np

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def vector(v):
        return " ".join(str(x) for x in v)

    def link(name, size, center, mass):
        return (
            f'<link name="{name}"><inertial><origin xyz="{vector(center)}"/>'
            f'<mass value="{mass}"/><inertia ixx=".003" iyy=".003" izz=".003" ixy="0" ixz="0" iyz="0"/>'
            f'</inertial><visual><origin xyz="{vector(center)}"/><geometry><box size="{vector(size)}"/></geometry></visual>'
            f'<collision><origin xyz="{vector(center)}"/><geometry><box size="{vector(size)}"/></geometry></collision></link>'
        )

    urdf = ['<robot name="synthetic_five">', link("root", (0.4, 0.3, 0.1), (0, 0, 0), 2)]
    mjcf = [
        '<mujoco model="synthetic_five"><compiler angle="radian"/>'
        '<worldbody><body name="root"><freejoint name="floating_root"/>'
        '<geom type="box" size=".2 .15 .05" mass="2"/>'
    ]
    for name in URDF_ORDER:
        size = (0.05, 0.05, 0.05) if name == "mast" else (0.045, 0.045, 0.24)
        center = (0, 0, 0) if name == "mast" else (0, 0, -0.12)
        urdf.append(link(name, size, center, 0.2))
        urdf.append(
            f'<joint name="{name}_joint" type="revolute"><parent link="root"/>'
            f'<child link="{name}"/><origin xyz="{vector(OFFSETS[name])}"/><axis xyz="0 1 0"/>'
            '<limit lower="-1" upper="1" effort="10" velocity="10"/></joint>'
        )
    urdf.append("</robot>")
    for name in SIM_ORDER:
        size = ".025 .025 .025" if name == "mast" else ".0225 .0225 .12"
        center = "0 0 0" if name == "mast" else "0 0 -.12"
        mjcf.append(
            f'<body name="{name}" pos="{vector(OFFSETS[name])}">'
            f'<inertial pos="{center}" mass=".2" diaginertia=".003 .003 .003"/>'
            f'<joint name="{name}_joint" type="hinge" axis="0 1 0" range="-1 1"/>'
            f'<geom type="box" size="{size}" pos="{center}"/></body>'
        )
    mjcf.append("</body></worldbody></mujoco>")
    urdf_path = directory / "synthetic_five.urdf"
    urdf_path.write_text("".join(urdf))
    mjcf_path = directory / "synthetic_five.xml"
    mjcf_path.write_text("".join(mjcf))
    paths = []
    for index, frames in enumerate((51, 76)):
        t = np.arange(frames, dtype=np.float32) * 0.02
        q = np.stack(
            [np.full(frames, 0.2) if n == "mast_joint" else 0.025 * np.sin(t * (index + 1)) for n in SOURCE_ORDER],
            axis=-1,
        )
        qd = np.stack(
            [
                np.zeros(frames) if n == "mast_joint" else 0.025 * (index + 1) * np.cos(t * (index + 1))
                for n in SOURCE_ORDER
            ],
            axis=-1,
        )
        p = np.zeros((frames, 1, 3))
        p[:, :, 2] = 0.31
        path = directory / f"clip_{index}.npz"
        np.savez_compressed(
            path,
            fps=np.float32(50),
            robot_name="synthetic_five",
            quaternion_order="wxyz",
            schema_version=np.int32(1),
            source_fps=np.float32(50),
            coordinate_convention="world_z_up_x_forward_m_rad_s",
            joint_names=SOURCE_ORDER,
            body_names=["root"],
            joint_pos=q.astype(np.float32),
            joint_vel=qd.astype(np.float32),
            body_pos_w=p.astype(np.float32),
            body_quat_w=np.tile([1.0, 0, 0, 0], (frames, 1, 1)).astype(np.float32),
            body_lin_vel_w=np.zeros((frames, 1, 3), dtype=np.float32),
            body_ang_vel_w=np.zeros((frames, 1, 3), dtype=np.float32),
        )
        paths.append(path)
    (directory / "motions.yaml").write_text(
        "motion_group:\n  synthetic:\n" + "".join(f"    - {p.name}\n" for p in paths)
    )
    return paths, urdf_path, mjcf_path


def resources(data_root):
    directory = Path(data_root) / "synthetic"
    return dict(urdf=directory / "synthetic_five.urdf",
                mjcf=directory / "synthetic_five.xml",
                usd=directory / "usd/synthetic_five/synthetic_five.usda",
                normalized_directory=directory)


def prepare_inputs(args):
    directory = Path(args.data_root) / "synthetic"
    paths, urdf, mjcf = write_inputs(directory)
    usd = directory / "usd" / "synthetic_five" / "synthetic_five.usda"
    if not usd.is_file():
        import isaacsim.asset.importer.utils.impl as utils
        from pxr import Plug

        Plug.Registry().RegisterPlugins(os.path.join(os.path.dirname(utils.__file__), "schemas"))
        from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig

        MJCFImporter(MJCFImporterConfig(mjcf_path=str(mjcf), usd_path=str(directory / "usd"))).import_mjcf()
    return paths, urdf, usd


def configured_asset(cfg):
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab_newton.sim.schemas import NewtonArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

    from supermimic.envs.actuators.delayed_pd import DelayedPDActuatorCfg

    if cfg.actuator_type not in ("delayed_pd", "implicit"):
        raise ValueError("Synthetic example supports existing PD actuators only")
    if cfg.actuator_type == "implicit" and cfg.max_delay:
        raise ValueError("Implicit actuators do not implement delay")
    actuators = {}
    for name in JOINTS:
        cls = ImplicitActuatorCfg if cfg.actuator_type == "implicit" else DelayedPDActuatorCfg
        extra = (
            {}
            if cfg.actuator_type == "implicit"
            else dict(
                min_delay=cfg.min_delay, max_delay=cfg.max_delay, effort_limit=10.0, velocity_limit=10.0, armature=0.03
            )
        )
        actuators[name] = cls(
            joint_names_expr=[name],
            stiffness=40.0,
            damping=2.0,
            effort_limit_sim=10.0,
            velocity_limit_sim=10.0,
            **extra,
        )
    asset = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(cfg.robot_usd),
            variants={"Physics": "physx"},
            activate_contact_sensors=False,
            rigid_props=PhysxRigidBodyCfg(disable_gravity=False, linear_damping=0.0, angular_damping=0.0),
            articulation_props=[
                PhysxArticulationCfg(enabled_self_collisions=cfg.self_collisions),
                NewtonArticulationCfg(self_collision_enabled=cfg.self_collisions),
            ],
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.31),
            joint_pos={n: (0.2 if n == "mast_joint" else 0.0) for n in JOINTS},
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators=actuators,
    )
    return asset, [0.25 * 10 / 40 for _ in ACTIONS]
