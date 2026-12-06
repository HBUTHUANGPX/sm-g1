import ast
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2] / "src/supermimic"


def test_rotation_helpers_have_one_math_owner():
    from supermimic.math.rotations import IDENTITY_6D, mat_to_6d, rpy_to_mat

    torch.testing.assert_close(rpy_to_mat((0., 0., 0.)), torch.eye(3), rtol=0, atol=0)
    torch.testing.assert_close(IDENTITY_6D, mat_to_6d(torch.eye(3)), rtol=0, atol=0)
    assert "_rpy_to_matrix" not in (ROOT / "math/kinematics.py").read_text()


def test_runtime_configuration_defaults_are_explicit():
    from supermimic.tasks.tracking.configuration import EvalPhysicsDefaultsCfg, ResetNoiseCfg

    reset = ResetNoiseCfg()
    assert (reset.pos_xy, reset.pos_z, reset.rot, reset.vel_xy, reset.vel_z, reset.ang_vel, reset.joint) == (
        .05, .01, (.1, .1, .2), .5, .2, (.52, .52, .78), .1)
    assert EvalPhysicsDefaultsCfg().ground_friction == .3
    assert not (ROOT / "envs/core/simulation.py").exists()


def test_source_has_no_project_private_symbol_imports():
    errors = []
    for path in ROOT.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").startswith("supermimic")):
                errors.extend((str(path.relative_to(ROOT)), alias.name) for alias in node.names
                              if alias.name.startswith("_") and not alias.name.startswith("__"))
    assert not errors, errors


def test_push_and_perception_defaults_have_configuration_owners():
    from supermimic.evaluation.profiles import StandingPushCfg
    from supermimic.learning.config.perception import PerceptionSensorCfg

    push = StandingPushCfg()
    assert (push.upright_threshold, push.root_height_tolerance, push.final_dwell_steps) == (.8, .25, 25)
    sensors = PerceptionSensorCfg()
    assert sensors.depth_shape == (40, 40)
    assert sensors.height_scan_shape == (21, 9)
    assert sensors.height_scan_dim == 189
    assert sensors.invalid_depth == -1.


def test_motion_options_propagate_to_reference_and_sampler(tmp_path):
    from supermimic.data.motion import MotionLib
    from supermimic.data.reference import StaticReference
    from supermimic.data.sampling import MasterySampler
    from supermimic.robots.registry import get_robot
    from supermimic.robots.synthetic.data import write_inputs

    paths, urdf, _ = write_inputs(tmp_path)
    kin = get_robot("synthetic").kinematics(urdf, "cpu")
    motion = MotionLib(paths, kin, "cpu", bin_frames=10, fk_chunk_frames=7, goal_joint_vel_scale=.25)
    assert motion.original_clip_len.tolist() == [51, 76]
    assert motion.clip_len.tolist() == [51, 81]
    assert MasterySampler(motion, 2, "cpu").bin_frames == 10
    frames = motion.clip_start
    provider = StaticReference(motion)
    ref = provider.sample(*provider.locate(frames), goal_frames=2)
    assert ref.goal_joint_vel_scale == .25
    torch.testing.assert_close(ref.goal(), motion.goal(frames, 2), rtol=0, atol=0)


def test_evaluation_physics_checkpoint_roundtrip():
    from dataclasses import replace

    from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG
    from supermimic.tasks.tracking.mdp_serialization import mdp_extension, update_mdp

    cfg = update_mdp(DEFAULT_MDP_CFG, {"domain_randomization": {"friction": [0.4, 1.3]}})
    extension = mdp_extension(cfg)
    assert "evaluation" not in extension["domain_randomization"]
    assert update_mdp(DEFAULT_MDP_CFG, {k: v for k, v in extension.items() if k != "version"}) == cfg
    domain = cfg.domain_randomization
    cfg = replace(cfg, domain_randomization=replace(domain, evaluation=replace(domain.evaluation, friction=0.7)))
    extension = mdp_extension(cfg)
    assert extension["domain_randomization"]["evaluation"]["friction"] == 0.7
    assert update_mdp(DEFAULT_MDP_CFG, {k: v for k, v in extension.items() if k != "version"}) == cfg


def test_evaluation_physics_rejects_float32_overflow():
    import pytest

    from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG
    from supermimic.tasks.tracking.mdp_serialization import checkpoint_mdp, update_mdp

    for field in ("ground_friction", "friction", "calibration", "com"):
        value = [0., 1e100, 0.] if field == "com" else 1e100
        changes = {"domain_randomization": {"evaluation": {field: value}}}
        with pytest.raises(ValueError, match="float32"):
            update_mdp(DEFAULT_MDP_CFG, changes)
        with pytest.raises(ValueError, match="float32"):
            checkpoint_mdp({"config": {}, "mdp": {"version": 1, **changes}})
