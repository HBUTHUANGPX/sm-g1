import hashlib
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("download_lafan1", ROOT / "src/supermimic/assets/download_lafan1.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_pinned_source_identity_checks_bytes_and_catalog(tmp_path):
    folder = tmp_path / "lafan1_g1"
    folder.mkdir()
    raw = b"source bytes\n"
    (folder / "one.csv").write_bytes(raw)
    entries = [
        {
            "path": "g1/one.csv",
            "size": len(raw),
            "oid": hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest(),
        }
    ]
    assert module.verify_sources(entries, tmp_path)["verified_clips"] == 1
    (folder / "one.csv").write_bytes(b"changed data\n")
    with pytest.raises(ValueError):
        module.verify_sources(entries, tmp_path)
    (folder / "other.csv").write_bytes(raw)
    with pytest.raises(ValueError):
        module.verify_sources(entries, tmp_path)


@pytest.mark.parametrize("field,value", [("schema_version", 99), ("coordinate_convention", "y_up_centimetres")])
def test_normalized_motion_rejects_unknown_schema_or_coordinates(tmp_path, field, value):
    import numpy as np
    from test_robot_motion import fixture

    from supermimic.data.motion import MotionLib

    path, kin = fixture(tmp_path)
    with np.load(path) as data:
        values = dict(data)
    values[field] = value
    np.savez(path, **values)
    with pytest.raises(ValueError):
        MotionLib([path], kin, "cpu")
