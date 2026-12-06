"""Explicit synthetic motion fixture, not real-robot tracking data."""
import os
from pathlib import Path

import numpy as np

from supermimic.robots.synthetic.asset import write_assets
from supermimic.robots.synthetic.specification import SOURCE_ORDER
from supermimic.tasks.tracking.configuration import DEFAULT_TIMING_CFG


def write_inputs(directory):
    directory = Path(directory)
    urdf_path, mjcf_path = write_assets(directory)
    paths = []
    for index, frames in enumerate((51, 76)):
        t = np.arange(frames, dtype=np.float32) * DEFAULT_TIMING_CFG.control_dt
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


