"""Public parameterized task creation through the real native runtime."""

import os
from pathlib import Path

import gymnasium as gym
import pytest
import torch

from supermimic.robots.registry import get_robot

DATA = os.environ.get("SUPERMIMIC_NATIVE_DATA_ROOT")
pytestmark = pytest.mark.skipif(not DATA, reason="Set SUPERMIMIC_NATIVE_DATA_ROOT")


def recipe():
    data = Path(DATA).resolve()
    return dict(
        backend="newton", robot_name="synthetic",
        robot_urdf=str(data / "synthetic/synthetic_five.urdf"),
        robot_usd=str(data / "synthetic/usd/synthetic_five/synthetic_five.usda"),
        ground_usd=str(data / "ground/default_ground_plane.usda"),
        recovery_enabled=False, reset_noise=False,
    )


def test_registered_recipe_runs_original_manager_without_robot_specific_defaults():
    from isaaclab.app import launch_simulation

    from supermimic.data.motion import MotionLib
    from supermimic.envs.configs.tracking import TrackingEnvCfg
    from supermimic.envs.core.manager_based import SuperMimicRLEnv

    values = recipe()
    launch_cfg = TrackingEnvCfg(**values)
    launch_cfg.scene.num_envs = 2
    values["scene"] = launch_cfg.scene
    kin = get_robot("synthetic").kinematics(values["robot_urdf"], "cuda:0")
    motion = MotionLib.from_yaml(Path(DATA) / "synthetic/motions.yaml", kin, "cuda:0")
    with launch_simulation(launch_cfg.sim, {"viz": "none", "device": "cuda:0"}):
        env = gym.make("SuperMimic-Tracking-v0", robot="synthetic", recipe=values, motion=motion)
        try:
            assert isinstance(env.unwrapped, SuperMimicRLEnv)
            assert env.unwrapped.cfg.torso_body_name == "root"
            assert env.unwrapped.cfg.actuator_type == "delayed_pd"
            env.reset()
            obs, reward, terminated, truncated, _ = env.step(torch.zeros(2, 4, device="cuda:0"))
            assert all(torch.isfinite(value).all() for value in obs.values())
            assert torch.isfinite(reward).all()
            assert terminated.shape == truncated.shape == (2,)
        finally:
            env.close()


def test_evaluation_config_requirement_fails_before_native_construction():
    from supermimic.envs.configs.tracking import TrackingEnvCfg, make_tracking_env

    cfg = TrackingEnvCfg(**recipe(), eval_mode=True)
    with pytest.raises(ValueError, match="TrackingEvaluationEnvCfg"):
        make_tracking_env(cfg=cfg)


def test_public_base_config_constructs_without_private_robot_defaults():
    from supermimic.envs.configs.base import SuperMimicEnvCfg

    cfg = SuperMimicEnvCfg(robot_usd="fixture.usda")
    assert cfg.robot_name == "synthetic"
    assert cfg.actuator_type == "delayed_pd"
    assert cfg.self_collisions is True
    assert cfg.action_dim == 4
