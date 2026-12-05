"""Convert declared-robot LAFAN1 retarget CSVs to the original MotionLib NPZ schema.

Source: lvhaidong/LAFAN1_Retargeting_Dataset, pinned by the repository downloader.
CSV: root xyz metres, quaternion xyzw, ordered state joint positions radians, at 30 Hz.
NPZ: 50 Hz, quaternion wxyz, world root velocities. Only the root body is stored:
the original MotionLib recomputes tracked-body quantities through its URDF FK.
"""

import hashlib
import io
import json
import tempfile
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import torch

from supermimic.core.rotations import quat_slerp, quat_to_mat, so3_log


def _cache_contract(spec):
    return json.dumps(
        dict(
            robot=spec.robot_id,
            joints=spec.joint_names,
            root=spec.root_body_name,
            source_fps=30,
            target_fps=50,
            source_quaternion="xyzw",
            target_quaternion="wxyz",
            converter_version=1,
        ),
        sort_keys=True,
    )


def convert_clip(source, destination, *, spec):
    source, destination = Path(source), Path(destination)
    source_bytes = source.read_bytes()
    raw = np.loadtxt(io.BytesIO(source_bytes), delimiter=",", dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 7 + len(spec.joint_names) or raw.shape[0] < 2 or not np.isfinite(raw).all():
        raise ValueError("Expected finite [T>=2,7+state_joints] retarget CSV")
    data = torch.from_numpy(raw)
    quat = data[:, [6, 3, 4, 5]]
    norm = torch.linalg.vector_norm(quat, dim=-1, keepdim=True)
    if (norm < 1e-8).any():
        raise ValueError("Zero root quaternion")
    quat = quat / norm
    count = int(np.floor((len(raw) - 1) / 30 / 0.02 + 1e-9)) + 1
    t = torch.arange(count, dtype=torch.float64) * 0.02 * 30
    i = t.floor().long().clamp(max=len(raw) - 2)
    alpha = (t - i).clamp(0, 1)
    pos = torch.lerp(data[i, :3], data[i + 1, :3], alpha[:, None])
    joints = torch.lerp(data[i, 7:], data[i + 1, 7:], alpha[:, None])
    q = quat_slerp(quat[i], quat[i + 1], alpha)
    R = quat_to_mat(q)
    velocity = torch.gradient(pos, spacing=(0.02,), dim=(0,))[0]
    joint_velocity = torch.gradient(joints, spacing=(0.02,), dim=(0,))[0]
    omega = torch.empty_like(pos)
    omega[0] = so3_log(R[1] @ R[0].T) / 0.02
    omega[-1] = so3_log(R[-1] @ R[-2].T) / 0.02
    omega[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / 0.04
    destination.parent.mkdir(parents=True, exist_ok=True)

    def array(x):
        return x.numpy().astype(np.float32)

    payload = dict(
        fps=np.float32(50),
        robot_name=spec.robot_id,
        quaternion_order="wxyz",
        joint_names=np.asarray(spec.joint_names),
        body_names=np.asarray([spec.root_body_name]),
        joint_pos=array(joints),
        joint_vel=array(joint_velocity),
        body_pos_w=array(pos[:, None]),
        body_quat_w=array(q[:, None]),
        body_lin_vel_w=array(velocity[:, None]),
        body_ang_vel_w=array(omega[:, None]),
        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        schema_version=np.int32(1),
        conversion_contract=_cache_contract(spec),
    )
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".npz", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        np.savez_compressed(temporary, **payload)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return count


def ensure_clip(source, destination, *, spec):
    """Return the consumed source digest, refreshing stale or corrupt cache files."""
    source, destination = Path(source), Path(destination)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    try:
        with np.load(destination, allow_pickle=False) as cache:
            if (
                str(cache["source_sha256"]) == digest
                and int(cache["schema_version"]) == 1
                and str(cache["robot_name"]) == spec.robot_id
                and str(cache["conversion_contract"]) == _cache_contract(spec)
                and tuple(cache["joint_names"]) == spec.joint_names
                and str(cache["quaternion_order"]) == "wxyz"
                and tuple(cache["body_names"]) == (spec.root_body_name,)
                and cache["joint_pos"].ndim == 2
                and cache["joint_pos"].shape[0] >= 2
            ):
                from supermimic.data.motion import MotionLib

                MotionLib._validate_fields(cache, str(destination), robot_name=spec.robot_id)
                return digest
    except (OSError, ValueError, KeyError, EOFError, BadZipFile):
        pass
    convert_clip(source, destination, spec=spec)
    with np.load(destination, allow_pickle=False) as cache:
        return str(cache["source_sha256"])


def catalog_steps(directory, spec, *, expected_count=None):
    sources = sorted(Path(directory).glob("*.csv"))
    if not sources or (expected_count is not None and len(sources) != expected_count):
        raise ValueError(f"Expected {expected_count or 'nonempty'} retarget CSV clips, found {len(sources)}")
    lengths = {}
    for source in sources:
        raw = np.loadtxt(source, delimiter=",", dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] != 7 + len(spec.joint_names) or len(raw) < 2 or not np.isfinite(raw).all():
            raise ValueError(f"Expected finite [T>=2,7+state_joints] retarget CSV: {source.name}")
        if (np.linalg.norm(raw[:, 3:7], axis=1) < 1e-8).any():
            raise ValueError(f"Zero root quaternion: {source.name}")
        lengths[source.stem] = int(np.floor((len(raw) - 1) / 30 / 0.02 + 1e-9))
    return lengths
