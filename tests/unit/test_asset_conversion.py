import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
s = importlib.util.spec_from_file_location("asset_converter", ROOT / "src/supermimic/assets/urdf_to_usd.py")
module = importlib.util.module_from_spec(s)
s.loader.exec_module(module)


def source(tmp_path, mesh=False):
    p = tmp_path / "robot.urdf"
    p.write_text(
        '<robot name="fixture"><link name="root">'
        + ('<visual><geometry><mesh filename="mesh.stl"/></geometry></visual>' if mesh else "")
        + "</link></robot>"
    )
    return p


def test_reject_existing_destination_without_touching_source(tmp_path):
    p = source(tmp_path)
    before = p.read_bytes()
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep").write_text("keep")
    with pytest.raises(FileExistsError):
        module.prepare_conversion(p, out)
    assert p.read_bytes() == before and (out / "keep").read_text() == "keep"


def test_reject_missing_mesh_before_creating_output(tmp_path):
    p = source(tmp_path, True)
    out = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        module.prepare_conversion(p, out)
    assert not out.exists()


def test_reject_non_robot_document(tmp_path):
    p = tmp_path / "bad.urdf"
    p.write_text("<config/>")
    with pytest.raises(ValueError, match="robot"):
        module.prepare_conversion(p, tmp_path / "out")


def test_explicit_settings_preserve_authored_physics(tmp_path):
    p = source(tmp_path)
    settings, hashes = module.prepare_conversion(p, tmp_path / "out")
    assert settings["merge_fixed_joints"] is False and settings["merge_mesh"] is False
    assert settings["collision_from_visuals"] is False and settings["collision_type"] == "Convex Hull"
    assert settings["allow_self_collision"] is False and settings["fix_base"] is False
    assert all(
        settings[k] is None
        for k in (
            "link_density",
            "joint_drive_type",
            "joint_target_type",
            "override_joint_stiffness",
            "override_joint_damping",
        )
    )
    assert str(p.resolve()) in hashes and len(hashes[str(p.resolve())]) == 64
    assert not (tmp_path / "out").exists()


def test_source_manifest_includes_referenced_mesh(tmp_path):
    p = source(tmp_path, True)
    mesh = tmp_path / "mesh.stl"
    mesh.write_bytes(b"fixture")
    _, hashes = module.prepare_conversion(p, tmp_path / "out", self_collisions=True)
    assert len(hashes) == 2 and str(mesh.resolve()) in hashes
