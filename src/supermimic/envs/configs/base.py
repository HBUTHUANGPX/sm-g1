"""Compose scene, control and manager terms from the selected robot and task."""

from __future__ import annotations

from typing import Literal

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (
    ActionTermCfg,
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg
from isaaclab_physx.physics import PhysxCfg

from supermimic.envs.mdp.commands import SuperMimicMotionCommandCfg
from supermimic.learning.config.perception import DEFAULT_SENSOR_CFG
from supermimic.robots.registry import get_robot
from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG, DEFAULT_TIMING_CFG

MDP_MODULE = "supermimic.envs.mdp"





def _uniform_noise(width):
    return UniformNoiseCfg(n_min=-width, n_max=width)


@configclass
class SuperMimicObservationsCfg:
    @configclass
    class ObsGroupCfg(ObservationGroupCfg):
        # The two independently controlled neck joints remain in proprioception.
        joint_pos_residual = ObservationTermCfg(
            func=f"{MDP_MODULE}.observations:joint_pos_residual",
            noise=_uniform_noise(DEFAULT_MDP_CFG.noise.joint_pos),
        )
        joint_vel = ObservationTermCfg(
            func=f"{MDP_MODULE}.observations:joint_vel",
            noise=_uniform_noise(DEFAULT_MDP_CFG.noise.joint_vel),
        )
        body_ang_vel = ObservationTermCfg(
            func=f"{MDP_MODULE}.observations:body_ang_vel",
            noise=_uniform_noise(DEFAULT_MDP_CFG.noise.angular_velocity),
        )
        projected_gravity = ObservationTermCfg(
            func=f"{MDP_MODULE}.observations:projected_gravity",
            noise=_uniform_noise(DEFAULT_MDP_CFG.noise.projected_gravity),
        )
        last_action = ObservationTermCfg(func=f"{MDP_MODULE}.observations:last_action")
        concatenate_terms = True
        enable_corruption = True

    @configclass
    class CommandGroupCfg(ObservationGroupCfg):
        motion_goal = ObservationTermCfg(func=f"{MDP_MODULE}.observations:motion_goal")
        concatenate_terms = True
        enable_corruption = False

    @configclass
    class RelativeOrientationCfg(ObservationGroupCfg):
        ref_root_rot6d_in_root = ObservationTermCfg(
            func=f"{MDP_MODULE}.observations:ref_root_rot6d_in_root",
            noise=_uniform_noise(DEFAULT_MDP_CFG.noise.relative_orientation),
        )
        concatenate_terms = True
        enable_corruption = True

    supermimic_obs = ObsGroupCfg()
    supermimic_command = CommandGroupCfg()
    supermimic_relative_orientation: RelativeOrientationCfg | None = None


@configclass
class SuperMimicActionCfg:
    @configclass
    class JointPositionActionCfg(ActionTermCfg):
        class_type = f"{MDP_MODULE}.actions:ResidualJointPositionAction"
        asset_name: str = "robot"
        action_dim: int | None = None

    joint_pos = JointPositionActionCfg()


@configclass
class SuperMimicCommandCfg:
    motion = SuperMimicMotionCommandCfg(step_dt=DEFAULT_MDP_CFG.timing.control_dt, gamma=0.99)


@configclass
class SuperMimicRewardCfg:
    """The same unscaled terms as MDP.reward; RewardManager multiplies by dt."""

    body_position = RewardTermCfg(
        func=f"{MDP_MODULE}.rewards:body_position_tracking",
        weight=DEFAULT_MDP_CFG.reward.w_body_pos,
        params={"std": DEFAULT_MDP_CFG.reward.body_pos_std},
    )
    body_orientation = RewardTermCfg(
        func=f"{MDP_MODULE}.rewards:body_orientation_tracking",
        weight=DEFAULT_MDP_CFG.reward.w_body_ori,
        params={"std": DEFAULT_MDP_CFG.reward.body_ori_std},
    )
    body_linvel = RewardTermCfg(
        func=f"{MDP_MODULE}.rewards:body_linvel_tracking",
        weight=DEFAULT_MDP_CFG.reward.w_body_linvel,
        params={"std": DEFAULT_MDP_CFG.reward.body_linvel_std},
    )
    body_angvel = RewardTermCfg(
        func=f"{MDP_MODULE}.rewards:body_angvel_tracking",
        weight=DEFAULT_MDP_CFG.reward.w_body_angvel,
        params={"std": DEFAULT_MDP_CFG.reward.body_angvel_std},
    )
    root_position = RewardTermCfg(
        func=f"{MDP_MODULE}.rewards:root_position_tracking",
        weight=DEFAULT_MDP_CFG.reward.w_root_pos,
        params={"std": DEFAULT_MDP_CFG.reward.root_pos_std},
    )
    root_orientation = RewardTermCfg(
        func=f"{MDP_MODULE}.rewards:root_orientation_tracking",
        weight=DEFAULT_MDP_CFG.reward.w_root_ori,
        params={"std": DEFAULT_MDP_CFG.reward.root_ori_std},
    )
    action_rate = RewardTermCfg(func=f"{MDP_MODULE}.rewards:action_rate_penalty", weight=DEFAULT_MDP_CFG.reward.w_action_rate)
    joint_limit = RewardTermCfg(func=f"{MDP_MODULE}.rewards:joint_limit_penalty", weight=DEFAULT_MDP_CFG.reward.w_joint_limit)


@configclass
class SuperMimicTerminationCfg:
    height = TerminationTermCfg(
        func=f"{MDP_MODULE}.terminations:height_termination",
        params={"threshold": DEFAULT_MDP_CFG.reward.term_height},
    )
    tilt = TerminationTermCfg(
        func=f"{MDP_MODULE}.terminations:tilt_termination",
        params={"threshold": DEFAULT_MDP_CFG.reward.term_tilt},
    )
    motion_end = TerminationTermCfg(func=f"{MDP_MODULE}.terminations:motion_end", time_out=True)
    time_out = TerminationTermCfg(func=f"{MDP_MODULE}.terminations:time_out", time_out=True)
    ankle: TerminationTermCfg | None = None
    wrist: TerminationTermCfg | None = None


@configclass
class SuperMimicEventCfg:
    # Per-environment physical properties (friction, torso COM) are randomized once
    # at startup so episode resets do not trigger physics model rebuilds.
    randomize_physics = EventTermCfg(
        func=f"{MDP_MODULE}:randomize_physics_parameters",
        mode="startup",
    )
    # Per-episode joint calibration offsets only update xi and precede the command's
    # state write without mutating the physics model.
    randomize_calibration = EventTermCfg(
        func=f"{MDP_MODULE}:randomize_joint_calibration",
        mode="reset",
    )


@configclass
class SuperMimicCurriculumCfg:
    # Statistics are updated once per vector step, including ranks with no
    # resets. The reset curriculum reports them; it must not update them again.
    update_bin_returns = CurriculumTermCfg(func=f"{MDP_MODULE}:update_motion_bin_returns")


@configclass
class SuperMimicSceneCfg(InteractiveSceneCfg):
    num_envs: int = 4096
    env_spacing: float = 2.5
    replicate_physics: bool = True
    terrain = None
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
                static_friction=DEFAULT_MDP_CFG.domain_randomization.friction[0],
                dynamic_friction=DEFAULT_MDP_CFG.domain_randomization.friction[0],
                restitution=0.0,
                friction_combine_mode="max",
                restitution_combine_mode="max",
            ),
        ),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )

    def bind_ground_friction(self, ranges, *, eval_mode):
        material = self.ground.spawn.physics_material
        friction = ranges.evaluation.ground_friction if eval_mode else ranges.friction[0]
        material.static_friction = friction
        material.dynamic_friction = friction


@configclass
class SuperMimicEnvCfg(ManagerBasedRLEnvCfg):
    sim = sim_utils.SimulationCfg(dt=DEFAULT_TIMING_CFG.physics_dt, device="cuda:0", physics=PhysxCfg())
    decimation: int = DEFAULT_MDP_CFG.timing.decimation
    scene: SuperMimicSceneCfg = SuperMimicSceneCfg()
    observations: SuperMimicObservationsCfg = SuperMimicObservationsCfg()
    actions: SuperMimicActionCfg = SuperMimicActionCfg()
    commands: SuperMimicCommandCfg = SuperMimicCommandCfg()
    rewards: SuperMimicRewardCfg = SuperMimicRewardCfg()
    terminations: SuperMimicTerminationCfg = SuperMimicTerminationCfg()
    events: SuperMimicEventCfg = SuperMimicEventCfg()
    curriculum: SuperMimicCurriculumCfg = SuperMimicCurriculumCfg()
    episode_length_s: float = 10.0
    self_collisions: bool = True
    actuator_type: str | None = None
    min_delay: int = 0
    max_delay: int = 4
    neck_yaw: float = 0.0
    neck_pitch: float = 0.0
    reset_noise: bool = True
    recovery_enabled: bool = False
    eval_mode: bool = False
    clean_perception: bool = False
    raycast_backend: Literal["warp", "ovrtx"] = "warp"
    height_raycast_backend: Literal["warp", "ovrtx"] | None = None
    height_scan_frame: str = "yaw"
    height_scan_size: tuple[float, float] = DEFAULT_SENSOR_CFG.height_scan_size
    height_scan_resolution: float = DEFAULT_SENSOR_CFG.height_scan_resolution
    robot_name: str = "synthetic"
    goal_joint_names: tuple[str, ...] | None = None
    tracked_body_names: tuple[str, ...] | None = None
    action_dim: int | None = None
    torso_body_name: str | None = None
    robot_urdf: str | None = None
    ground_usd: str | None = None
    robot_usd: str | None = None
    goal_mode: str = "reference"
    actor_relative_orientation: bool = True
    motion_scene_file: str | None = None

    def __post_init__(self):
        super().__post_init__()

        preset = get_robot(self.robot_name)
        if self.actuator_type is None:
            self.actuator_type = preset.default_actuator_type
        spec = preset.specification(self)
        if self.torso_body_name is None:
            self.torso_body_name = spec.recovery_anchor or spec.root_body_name
        self.action_dim = len(spec.action_indices)
        self.scene.robot, self.action_scale = preset.asset(self)
        if len(self.action_scale) != self.action_dim:
            raise ValueError("Asset action scales must follow action_joint_names")
        self.actions.joint_pos.action_dim = self.action_dim
        if self.ground_usd:
            self.scene.ground.spawn.usd_path = self.ground_usd
