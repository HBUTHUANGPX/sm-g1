"""Analytic SuperMimic motion-tracking MDP for RX-P2."""

from __future__ import annotations

from dataclasses import replace

import torch

from mimic_baseline.tasks.supermimic.contracts.layouts import TaskLayout

from typing import TYPE_CHECKING
from mimic_baseline.tasks.supermimic.core.configuration import (
    DEFAULT_MDP_CFG,
    DomainRandRangesCfg,
    MdpCfg,
    ObsNoiseCfg,
    RewardCfg,
)
if TYPE_CHECKING:
    from mimic_baseline.tasks.supermimic.core.kinematics import RXP2Kinematics
    from mimic_baseline.tasks.supermimic.data.motion import MotionLib
from mimic_baseline.tasks.supermimic.data.reference import ReferenceBatch, ensure_static_reference
from mimic_baseline.tasks.supermimic.core.rotations import mat_to_6d, rot6d_to_mat, rot_angle_sq, yaw_mat


RELATIVE_ORIENTATION_DIM = 6
RELATIVE_ORIENTATION_NOISE = DEFAULT_MDP_CFG.noise.relative_orientation

# Compatibility values are derived from the default TaskLayout.  Production
# code below uses the explicit layout; these aliases are retained only for old
# imports and checkpoint tooling.
_DEFAULT_LAYOUT = TaskLayout()
ACT_DIM = _DEFAULT_LAYOUT.action_dim
NUM_J = _DEFAULT_LAYOUT.num_joints
STATE_DIM = _DEFAULT_LAYOUT.state_dim
OBS_DIM = _DEFAULT_LAYOUT.obs_dim
XI_DIM = _DEFAULT_LAYOUT.xi_dim
INV_DIM = _DEFAULT_LAYOUT.invariant_dim
CRITIC_EXTRA = _DEFAULT_LAYOUT.critic_dim - _DEFAULT_LAYOUT.invariant_dim
MAX_STEP_REWARD = DEFAULT_MDP_CFG.reward.max_step_reward(DEFAULT_MDP_CFG.timing)
OBS_NOISE = DEFAULT_MDP_CFG.noise.vector(_DEFAULT_LAYOUT)


def flatten_state(
    state: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Pack ``(p,R,v,w,q,qd)`` into the 73-D state with a 6-D rotation."""
    p, rotation, velocity, angular_velocity, joint_pos, joint_vel = state
    return torch.cat(
        (
            p,
            mat_to_6d(rotation),
            velocity,
            angular_velocity,
            joint_pos,
            joint_vel,
        ),
        dim=-1,
    )


def unflatten_state(
    packed: torch.Tensor, *, layout: TaskLayout = TaskLayout(),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack a 73-D state into pose, world velocity, and 29 joint tensors."""
    if packed.shape[-1] != layout.state_dim:
        raise ValueError(f"Expected packed state width {layout.state_dim}, got {packed.shape[-1]}.")
    return (
        packed[..., 0:3],
        rot6d_to_mat(packed[..., 3:9]),
        packed[..., 9:12],
        packed[..., 12:15],
        packed[..., layout.joint_pos],
        packed[..., layout.joint_vel],
    )


def invariant_features(
    state: tuple[torch.Tensor, ...],
    *,
    heading: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return the 33 heading- and position-invariant state features."""
    p, rotation, velocity, angular_velocity, joint_pos, joint_vel = state
    heading = yaw_mat(rotation) if heading is None else heading
    rotation_transpose = rotation.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(heading.transpose(-1, -2) @ rotation),
            (rotation_transpose @ velocity.unsqueeze(-1)).squeeze(-1),
            (rotation_transpose @ angular_velocity.unsqueeze(-1)).squeeze(-1),
            joint_pos,
            joint_vel,
        ),
        dim=-1,
    )


def relative_root_orientation(actual: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Tracking-style reference orientation in the actual base_link frame."""
    return mat_to_6d(actual.transpose(-1, -2) @ reference)


def normalize_xi(
    xi: torch.Tensor,
    *,
    layout: TaskLayout = TaskLayout(),
    ranges: DomainRandRangesCfg = DEFAULT_MDP_CFG.domain_randomization,
) -> torch.Tensor:
    """Normalize Table A.3 domain-randomization parameters."""
    if xi.shape[-1] != layout.xi_dim:
        raise ValueError(f"Expected xi width {layout.xi_dim}, got {xi.shape[-1]}.")
    return ranges.normalize(xi, layout)


class MDP:
    """Paper Appendix A observation, reward, termination, and critic features."""

    def __init__(
        self,
        kin: RXP2Kinematics,
        motion: MotionLib,
        default_q: torch.Tensor,
        cfg: RewardCfg = DEFAULT_MDP_CFG.reward,
        *,
        recovery_enabled: bool = False,
        reference=None,
        mdp_cfg: MdpCfg = DEFAULT_MDP_CFG,
    ) -> None:
        self.layout = TaskLayout.from_kinematics(kin)
        if default_q.shape[-1] != self.layout.num_joints:
            raise ValueError(f"default_q must end in {self.layout.num_joints}, got {tuple(default_q.shape)}.")
        self.kin = kin
        self.action_dim = self.layout.action_dim
        self.obs_dim = self.layout.obs_dim
        self.reference = reference if reference is not None else ensure_static_reference(motion)
        self.motion = self.reference.catalog
        self.default_q = default_q
        self.cfg = cfg
        self.mdp_cfg = mdp_cfg if cfg is mdp_cfg.reward else replace(mdp_cfg, reward=cfg)
        self.timing = self.mdp_cfg.timing
        self.noise_cfg = self.mdp_cfg.noise
        self.domain_rand_cfg = self.mdp_cfg.domain_randomization
        self.recovery_enabled = bool(recovery_enabled)
        bounded = torch.isfinite(kin.q_lo) & torch.isfinite(kin.q_hi)
        lower = torch.where(bounded, kin.q_lo, 0.0)
        upper = torch.where(bounded, kin.q_hi, 0.0)
        midpoint = (lower + upper) * 0.5
        half_range = (upper - lower) * 0.5
        self.soft_lo = midpoint - half_range * cfg.soft_limit_factor
        self.soft_hi = midpoint + half_range * cfg.soft_limit_factor
        self.soft_lo = torch.where(bounded, self.soft_lo, -torch.inf)
        self.soft_hi = torch.where(bounded, self.soft_hi, torch.inf)
        self.obs_noise = self.noise_cfg.vector(
            self.layout, device=default_q.device, dtype=torch.float32
        )

    def obs(
        self,
        state: tuple[torch.Tensor, ...],
        a_prev: torch.Tensor,
        xi: torch.Tensor,
    ) -> torch.Tensor:
        """Return proprioception only; reference orientation is intentionally absent."""
        _, rotation, _, angular_velocity, joint_pos, joint_vel = state
        gravity_body = -rotation[..., 2, :]
        angular_velocity_body = (
            rotation.transpose(-1, -2) @ angular_velocity.unsqueeze(-1)
        ).squeeze(-1)
        observation = torch.cat(
            (
                joint_pos - self.default_q - xi[..., self.layout.calibration],
                joint_vel,
                angular_velocity_body,
                gravity_body,
                a_prev,
            ),
            dim=-1,
        )
        if observation.shape[-1] != self.obs_dim:
            raise RuntimeError(
                f"Internal observation width {observation.shape[-1]} != {self.obs_dim}."
            )
        return observation

    def add_noise(self, observation: torch.Tensor, *, generator: torch.Generator | None = None) -> torch.Tensor:
        """Add Table A.1 uniform sensor noise to a noise-free observation."""
        draw = (torch.rand_like(observation) if generator is None else
                torch.rand(observation.shape, device=observation.device, dtype=observation.dtype, generator=generator))
        return observation + (
            2.0 * draw - 1.0
        ) * self.obs_noise

    def reward(
        self,
        state: tuple[torch.Tensor, ...],
        reference: ReferenceBatch,
        action: torch.Tensor,
        a_prev: torch.Tensor,
        terms: bool = False,
        *,
        body_state: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the Table A.2 tracking reward multiplied by the 20 ms step."""
        cfg = self.cfg
        ref = reference.now.detach()
        p, rotation, velocity, angular_velocity, joint_pos, joint_vel = state
        body_p, body_R, body_v, body_w = body_state if body_state is not None else self.kin.forward(
            p, rotation, velocity, angular_velocity, joint_pos, joint_vel
        )
        reference_p = ref.p
        reference_R = ref.R

        # BeyondMimic re-anchors reference bodies to robot XY and heading.
        anchor_rotation = self._yaw(rotation @ reference_R.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], reference_p[..., 2:3]), dim=-1)
        anchored_p = anchor.unsqueeze(-2) + (
            anchor_rotation.unsqueeze(-3)
            @ (ref.body_p - reference_p.unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
        anchored_R = anchor_rotation.unsqueeze(-3) @ ref.body_R

        body_position_error = ((anchored_p - body_p).square()).sum(-1).mean(-1)
        body_orientation_error = rot_angle_sq(anchored_R, body_R).mean(-1)
        body_linear_velocity_error = (
            (ref.body_v - body_v).square()
        ).sum(-1).mean(-1)
        body_angular_velocity_error = (
            (ref.body_w - body_w).square()
        ).sum(-1).mean(-1)
        root_position_error = (reference_p - p).square().sum(-1)
        root_orientation_error = rot_angle_sq(reference_R, rotation)

        tracking = (
            torch.exp(-body_position_error / cfg.body_pos_std**2)
            + torch.exp(-body_orientation_error / cfg.body_ori_std**2)
            + torch.exp(-body_linear_velocity_error / cfg.body_linvel_std**2)
            + torch.exp(-body_angular_velocity_error / cfg.body_angvel_std**2)
            + 0.5 * torch.exp(-root_position_error / cfg.root_pos_std**2)
            + 0.5 * torch.exp(-root_orientation_error / cfg.root_ori_std**2)
        )
        action_rate = (action - a_prev).square().sum(-1)
        joint_limit_error = (
            torch.relu(joint_pos - self.soft_hi) + torch.relu(self.soft_lo - joint_pos)
        ).sum(-1)
        reward = (
            tracking
            + cfg.w_action_rate * action_rate
            + cfg.w_joint_limit * joint_limit_error
        ) * self.timing.control_dt
        if not terms:
            return reward
        return reward, {
            "track": tracking * self.timing.control_dt,
            "e_body_pos": body_position_error,
            "e_body_ori": body_orientation_error,
            "e_body_linvel": body_linear_velocity_error,
            "e_body_angvel": body_angular_velocity_error,
            "e_root_pos": root_position_error,
            "e_root_ori": root_orientation_error,
            "action_rate": action_rate,
            "joint_limit": joint_limit_error,
        }

    def termination(
        self,
        state: tuple[torch.Tensor, ...],
        reference: ReferenceBatch,
        *,
        body_state: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """Return raw hard tracking failures; only the real manager samples them."""
        if self.recovery_enabled:
            endpoint_threshold = self.mdp_cfg.recovery.endpoint_threshold

            errors = self.tracking_errors(state, reference, body_state=body_state)
            raw = torch.cat((errors[..., :1] > self.cfg.term_height,
                             errors[..., 1:2] > self.cfg.term_tilt,
                             errors[..., 2:] > endpoint_threshold), -1)
            return raw.any(-1)
        p, rotation = state[0], state[1]
        reference_p = reference.now.p.detach()
        reference_R = reference.now.R.detach()
        height_error = (reference_p[..., 2] - p[..., 2]).abs()
        tilt_error = (reference_R[..., 2, 2] - rotation[..., 2, 2]).abs()
        return (height_error > self.cfg.term_height) | (
            tilt_error > self.cfg.term_tilt
        )

    def soft_termination(
        self,
        state: tuple[torch.Tensor, ...],
        reference: ReferenceBatch,
        tz: float = 0.02,
        tt: float = 0.04,
        *,
        recovery_role: torch.Tensor | None = None,
        ep_step: torch.Tensor | None = None,
        body_state: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """Return differentiable termination probability for imagined rollouts."""
        if self.recovery_enabled:
            from mimic_baseline.tasks.supermimic.core.recovery import soft_tracking_hazard

            if recovery_role is None or ep_step is None:
                raise ValueError("Recovery termination requires recovery_role and pre-step ep_step")
            return soft_tracking_hazard(
                self.tracking_errors(state, reference, body_state=body_state), recovery_role, ep_step,
                term_height=self.cfg.term_height, term_tilt=self.cfg.term_tilt,
                recovery_cfg=self.mdp_cfg.recovery, timing=self.timing,
            )
        p, rotation = state[0], state[1]
        reference_p = reference.now.p.detach()
        reference_R = reference.now.R.detach()
        height_error = (reference_p[..., 2] - p[..., 2]).abs()
        tilt_error = (reference_R[..., 2, 2] - rotation[..., 2, 2]).abs()
        alive = (
            1.0
            - torch.sigmoid(
                (height_error - self.cfg.term_height) / tz
            )
        ) * (
            1.0
            - torch.sigmoid((tilt_error - self.cfg.term_tilt) / tt)
        )
        return 1.0 - alive

    def _yaw(self, rotation):
        if self.recovery_enabled:
            from mimic_baseline.tasks.supermimic.core.recovery import recovery_yaw_mat
            return recovery_yaw_mat(rotation)
        return yaw_mat(rotation)

    def tracking_errors(self, state, reference: ReferenceBatch, *, body_state=None):
        from mimic_baseline.tasks.supermimic.core.recovery import tracking_errors

        bodies = self.kin.forward(*state) if body_state is None else body_state
        return tracking_errors(state, reference, bodies,
                               body_indices=getattr(self.kin, "recovery_body_indices", None))

    def critic_features(
        self,
        state: tuple[torch.Tensor, ...],
        reference: ReferenceBatch,
        xi_n: torch.Tensor,
        *,
        remaining: torch.Tensor | None = None,
        body_state: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        """Return invariant state, reference errors, and normalized context."""
        ref = reference.now.detach()
        p, rotation, velocity, angular_velocity, joint_pos, joint_vel = state
        heading = self._yaw(rotation)
        heading_transpose = heading.transpose(-1, -2)
        reference_p = ref.p
        reference_R = ref.R
        body_p = body_state[0] if body_state is not None else self.kin.forward(
            p, rotation, velocity, angular_velocity, joint_pos, joint_vel
        )[0]
        anchor_rotation = self._yaw(rotation @ reference_R.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], reference_p[..., 2:3]), dim=-1)
        anchored_p = anchor.unsqueeze(-2) + (
            anchor_rotation.unsqueeze(-3)
            @ (ref.body_p - reference_p.unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
        body_error = (
            heading_transpose.unsqueeze(-3)
            @ (anchored_p - body_p).unsqueeze(-1)
        ).squeeze(-1).flatten(-2)
        root_position_error = (
            heading_transpose @ (reference_p - p).unsqueeze(-1)
        ).squeeze(-1)
        orientation_error = relative_root_orientation(rotation, reference_R)
        features = torch.cat(
            (
                invariant_features(state, heading=heading) if self.recovery_enabled else invariant_features(state),
                ref.q - joint_pos,
                body_error,
                root_position_error,
                orientation_error,
                xi_n,
            ),
            dim=-1,
        )
        if features.shape[-1] != self.layout.critic_dim:
            raise RuntimeError(
                f"Internal critic width {features.shape[-1]} != "
                f"{self.layout.critic_dim}."
            )
        if self.recovery_enabled:
            if remaining is None or remaining.shape != reference.now.p.shape[:-1]:
                raise ValueError("Recovery critic requires one normalized remaining scalar per state")
            features = torch.cat((features, remaining.unsqueeze(-1)), -1)
        return features


__all__ = [
    "ACT_DIM",
    "CRITIC_EXTRA",
    "INV_DIM",
    "MAX_STEP_REWARD",
    "MDP",
    "NUM_J",
    "OBS_DIM",
    "OBS_NOISE",
    "RewardCfg",
    "STATE_DIM",
    "XI_DIM",
    "flatten_state",
    "invariant_features",
    "normalize_xi",
    "relative_root_orientation",
    "RELATIVE_ORIENTATION_DIM",
    "RELATIVE_ORIENTATION_NOISE",
    "unflatten_state",
]
