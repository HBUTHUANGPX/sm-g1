"""Shared task, timing and recovery settings.

The values in this module are the single source used by the analytic MDP and
the ManagerBased configuration.  Robot dimensions and body indices remain in
``TaskLayout`` and robot specifications; this module contains no morphology.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import torch

    from supermimic.contracts.layouts import TaskLayout


@dataclass(frozen=True)
class TimingCfg:
    physics_dt: float = 0.005
    decimation: int = 4

    @property
    def control_dt(self) -> float:
        return self.physics_dt * self.decimation


@dataclass(frozen=True)
class ObsNoiseCfg:
    joint_pos: float = 0.01
    joint_vel: float = 0.5
    angular_velocity: float = 0.2
    projected_gravity: float = 0.05
    relative_orientation: float = 0.05

    def vector(self, layout: "TaskLayout", *, device=None, dtype=None) -> "torch.Tensor":

        values = (
            [self.joint_pos] * layout.num_joints
            + [self.joint_vel] * layout.num_joints
            + [self.angular_velocity] * 3
            + [self.projected_gravity] * 3
            + [0.0] * layout.action_dim
        )
        return torch.tensor(values, device=device, dtype=dtype or torch.float32)


@dataclass(frozen=True)
class ResetNoiseCfg:
    pos_xy: float = 0.05
    pos_z: float = 0.01
    rot: tuple[float, float, float] = (0.1, 0.1, 0.2)
    vel_xy: float = 0.5
    vel_z: float = 0.2
    ang_vel: tuple[float, float, float] = (0.52, 0.52, 0.78)
    joint: float = 0.1


@dataclass(frozen=True)
class EvalPhysicsDefaultsCfg:
    ground_friction: float = 0.3
    friction: float = 1.0
    calibration: float = 0.0
    com: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class DomainRandRangesCfg:
    evaluation: EvalPhysicsDefaultsCfg = field(default_factory=EvalPhysicsDefaultsCfg)
    friction: tuple[float, float] = (0.3, 1.2)
    calibration_scale: float = 0.01
    com_scale: float = 0.05
    com_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-0.025, 0.025),
        (-0.05, 0.05),
        (-0.05, 0.05),
    )

    def normalize(self, xi: "torch.Tensor", layout: "TaskLayout") -> "torch.Tensor":

        lo, hi = self.friction
        if hi <= lo:
            raise ValueError("friction range must be increasing")
        return torch.cat(
            (
                (xi[..., :1] - (lo + hi) * 0.5) / ((hi - lo) * 0.5),
                xi[..., layout.calibration] / self.calibration_scale,
                xi[..., layout.com] / self.com_scale,
            ),
            dim=-1,
        )


@dataclass(frozen=True)
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_body_pos: float = 1.0
    w_body_ori: float = 1.0
    w_body_linvel: float = 1.0
    w_body_angvel: float = 1.0
    w_root_pos: float = 0.5
    w_root_ori: float = 0.5
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.20
    term_tilt: float = 0.8

    def __post_init__(self):
        for name in ("body_pos", "body_ori", "body_linvel", "body_angvel", "root_pos", "root_ori"):
            weight = getattr(self, f"w_{name}")
            if not isfinite(weight) or weight < 0:
                raise ValueError(f"w_{name} must be finite and nonnegative")
            width = getattr(self, f"{name}_std")
            if not isfinite(width) or width <= 0:
                raise ValueError(f"{name}_std must be finite and positive")
        if not isfinite(self.max_tracking_reward) or self.max_tracking_reward <= 0:
            raise ValueError("Tracking weights must have a finite positive sum")
        for name in ("w_action_rate", "w_joint_limit"):
            weight = getattr(self, name)
            if not isfinite(weight) or weight > 0:
                raise ValueError(f"{name} must be finite and nonpositive")

    @property
    def max_tracking_reward(self) -> float:
        return (
            self.w_body_pos
            + self.w_body_ori
            + self.w_body_linvel
            + self.w_body_angvel
            + self.w_root_pos
            + self.w_root_ori
        )

    def max_step_reward(self, timing: TimingCfg) -> float:
        return self.max_tracking_reward * timing.control_dt


@dataclass(frozen=True)
class RecoveryCfg:
    reset_probability: float = 0.15
    ground_clearance: float = 0.15
    protection_seconds: float = 4.0
    endpoint_threshold: float = 0.20
    position_width: float = 0.02
    tilt_width: float = 0.04
    root_time_constant: float = 3.0
    endpoint_time_constant: float = 0.5
    tracking_groups: tuple[str, ...] = ("height", "tilt", "ankle", "wrist")

    def protection_steps(self, timing: TimingCfg) -> int:
        return round(self.protection_seconds / timing.control_dt)

    def probabilities(self, timing: TimingCfg) -> tuple[float, float]:
        dt = timing.control_dt
        return (
            min(max(dt / self.root_time_constant, 0.0), 1.0),
            min(max(dt / self.endpoint_time_constant, 0.0), 1.0),
        )


@dataclass(frozen=True)
class MdpCfg:
    timing: TimingCfg = field(default_factory=TimingCfg)
    noise: ObsNoiseCfg = field(default_factory=ObsNoiseCfg)
    domain_randomization: DomainRandRangesCfg = field(default_factory=DomainRandRangesCfg)
    reward: RewardCfg = field(default_factory=RewardCfg)
    recovery: RecoveryCfg = field(default_factory=RecoveryCfg)


DEFAULT_MDP_CFG = MdpCfg()
DEFAULT_TIMING_CFG = DEFAULT_MDP_CFG.timing


__all__ = [
    "DEFAULT_MDP_CFG",
    "DEFAULT_TIMING_CFG",
    "DomainRandRangesCfg",
    "EvalPhysicsDefaultsCfg",
    "ResetNoiseCfg",
    "MdpCfg",
    "ObsNoiseCfg",
    "RecoveryCfg",
    "RewardCfg",
    "TimingCfg",
]
