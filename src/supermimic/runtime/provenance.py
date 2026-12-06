"""Content provenance, distinct from compatibility."""

import hashlib
import json
from pathlib import Path

import numpy as np

from supermimic.tasks.tracking.configuration import DEFAULT_TIMING_CFG


def input_provenance(motion, urdf, usd):
    """Content identity is evidence, separate from checkpoint compatibility."""


    def digest(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()

    motions = []
    for i, path in enumerate(motion.paths):
        with np.load(path, allow_pickle=False) as data:
            row = {
                "name": motion.names[i],
                "sha256": digest(path),
                "normalized_fps": 50,
                "original_frames": int(motion.original_clip_len[i]),
                "training_frames": int(motion.clip_len[i]),
                "original_endpoint_seconds": (int(motion.original_clip_len[i]) - 1) * DEFAULT_TIMING_CFG.control_dt,
                "joint_names": data["joint_names"].tolist(),
                "body_names": data["body_names"].tolist(),
                "quaternion_order": str(data["quaternion_order"])
                if "quaternion_order" in data
                else "wxyz (legacy default)",
            }
            for key in ("source_sha256", "conversion_contract", "source_fps", "coordinate_convention"):
                if key in data:
                    row[key] = str(data[key])
        motions.append(row)
    package = Path(__file__).resolve().parents[1]
    code = {str(p.relative_to(package)): digest(p) for p in sorted(package.rglob("*.py"))}
    assets = {"urdf": digest(urdf), "usd": digest(usd)}
    for path in sorted(Path(usd).parent.rglob("*")):
        if path.is_file() and path.suffix.lower() in (".usd", ".usda", ".usdc", ".png", ".jpg"):
            assets[str(path.relative_to(Path(usd).parent))] = digest(path)
    return {
        "format": "normalized_npz_v1",
        "coordinates": "world +Z up, +X forward; metres/radians/seconds",
        "resampling": "adapter-defined; normalized samples 50 Hz",
        "padding": "repeat final pose to 25-transition bins; padding velocities zero; evaluation uses original endpoints",
        "motions": motions,
        "assets_sha256": assets,
        "execution_code_sha256": hashlib.sha256(json.dumps(code, sort_keys=True).encode()).hexdigest(),
        "converter_sha256": code.get("data/converters/lafan1.py"),
    }
