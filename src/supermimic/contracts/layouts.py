"""Tensor layouts for the existing proprioceptive tracking representation.

Widths depend on both morphology and task selections. Indices are canonical,
not simulator or source-file order. No torch/simulator import is required.
"""

from dataclasses import dataclass, replace

# Ordered root state: position, 6D rotation, linear velocity, angular velocity.
ROOT_POS_DIM = 3
ROOT_ROT6D_DIM = 6
ROOT_LIN_VEL_DIM = 3
ROOT_ANG_VEL_DIM = 3
ROOT_STATE_DIM = ROOT_POS_DIM + ROOT_ROT6D_DIM + ROOT_LIN_VEL_DIM + ROOT_ANG_VEL_DIM
ROOT_HEIGHT_DIM = 1
INVARIANT_ROOT_DIM = ROOT_HEIGHT_DIM + ROOT_ROT6D_DIM + ROOT_LIN_VEL_DIM + ROOT_ANG_VEL_DIM
JOINT_STATE_DIM = 2  # Position and velocity per state/goal joint.
PROPRIO_ROOT_DIM = ROOT_ANG_VEL_DIM + ROOT_POS_DIM  # Angular velocity and gravity direction.
XI_FRICTION_DIM = 1
XI_COM_DIM = 3
XI_ROOT_DIM = XI_FRICTION_DIM + XI_COM_DIM  # Friction, then per-joint calibration, then COM.
BODY_POS_DIM = 3
ROOT_TRACKING_ERROR_DIM = ROOT_POS_DIM + ROOT_ROT6D_DIM

WM_ROOT_POS_FLOOR = 3e-3
WM_ROOT_ROT6D_FLOOR = 5e-3
WM_ROOT_LIN_VEL_FLOOR = 2e-2
WM_ROOT_ANG_VEL_FLOOR = 5e-2
WM_JOINT_POS_FLOOR = 3e-3
WM_JOINT_VEL_FLOOR = 5e-2


@dataclass(frozen=True)
class TaskLayout:
    num_joints: int
    action_indices: tuple[int, ...]
    num_bodies: int
    goal_indices: tuple[int, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "action_indices", tuple(self.action_indices))
        if self.goal_indices is not None:
            object.__setattr__(self, "goal_indices", tuple(self.goal_indices))
        if self.num_joints <= 0 or self.num_bodies <= 0:
            raise ValueError("Joint and tracked body counts must be positive")
        if self.goal_indices is None:
            object.__setattr__(self, "goal_indices", self.action_indices)
        for indices in (self.action_indices, self.goal_indices):
            if (
                not indices
                or len(set(indices)) != len(indices)
                or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < self.num_joints for i in indices)
            ):
                raise ValueError("Joint selection must be unique, nonempty and in range")

    @property
    def action_dim(self):
        return len(self.action_indices)

    @property
    def state_dim(self):
        return ROOT_STATE_DIM + JOINT_STATE_DIM * self.num_joints

    @property
    def invariant_dim(self):
        return INVARIANT_ROOT_DIM + JOINT_STATE_DIM * self.num_joints

    @property
    def obs_dim(self):
        return PROPRIO_ROOT_DIM + JOINT_STATE_DIM * self.num_joints + self.action_dim

    @property
    def xi_dim(self):
        return XI_ROOT_DIM + self.num_joints

    @property
    def goal_dim(self):
        return self.goal_width("reference")

    def goal_width(self, mode):
        if mode not in ("reference", "state_relative"):
            raise ValueError(f"Unknown goal mode: {mode}")
        return (ROOT_STATE_DIM if mode == "reference" else PROPRIO_ROOT_DIM) + JOINT_STATE_DIM * len(self.goal_indices)

    @property
    def critic_dim(self):
        return self.invariant_dim + self.num_joints + BODY_POS_DIM * self.num_bodies + ROOT_TRACKING_ERROR_DIM + self.xi_dim

    @property
    def joint_pos(self):
        return slice(ROOT_STATE_DIM, ROOT_STATE_DIM + self.num_joints)

    @property
    def joint_vel(self):
        return slice(ROOT_STATE_DIM + self.num_joints, self.state_dim)

    @property
    def calibration(self):
        return slice(XI_FRICTION_DIM, XI_FRICTION_DIM + self.num_joints)

    @property
    def com(self):
        return slice(XI_FRICTION_DIM + self.num_joints, self.xi_dim)

    @property
    def wm_error_floor(self):
        return (
            (WM_ROOT_POS_FLOOR,) * ROOT_POS_DIM
            + (WM_ROOT_ROT6D_FLOOR,) * ROOT_ROT6D_DIM
            + (WM_ROOT_LIN_VEL_FLOOR,) * ROOT_LIN_VEL_DIM
            + (WM_ROOT_ANG_VEL_FLOOR,) * ROOT_ANG_VEL_DIM
            + (WM_JOINT_POS_FLOOR,) * self.num_joints
            + (WM_JOINT_VEL_FLOOR,) * self.num_joints
        )

    def signature(self):
        return dict(
            version=1,
            num_joints=self.num_joints,
            action_indices=list(self.action_indices),
            goal_indices=list(self.goal_indices),
            num_bodies=self.num_bodies,
            representation="root_rot6d_proprio_v1",
            xi="friction_calibration_com_v1",
        )

    @classmethod
    def from_kinematics(cls, kin):
        if hasattr(kin, "layout"):
            return kin.layout
        if not all(hasattr(kin, field) for field in ("joint_names", "action_indices", "tracked_body_names")):
            raise ValueError("Kinematics requires a TaskLayout or joint_names, action_indices and tracked_body_names")
        return cls(len(kin.joint_names), tuple(kin.action_indices), len(kin.tracked_body_names))


@dataclass(frozen=True)
class TrackingTaskSpec:
    """Task selections; morphology and action ordering stay unchanged."""

    goal_joint_names: tuple[str, ...] | None = None
    tracked_body_names: tuple[str, ...] | None = None

    def bind(self, robot):

        from supermimic.contracts.robot import named_indices

        selected = (
            robot
            if self.tracked_body_names is None
            else replace(robot, tracked_body_names=tuple(self.tracked_body_names))
        )
        goals = selected.action_joint_names if self.goal_joint_names is None else tuple(self.goal_joint_names)
        return selected, TaskLayout(
            len(selected.joint_names),
            selected.action_indices,
            len(selected.tracked_body_names),
            named_indices(selected.joint_names, goals),
        )


def joint_selector(indices, device):
    """Cache a view for prefix selections and a device index for other orders."""
    indices = tuple(indices)
    if indices == tuple(range(len(indices))):
        return slice(0, len(indices))
    import torch

    return torch.tensor(indices, dtype=torch.long, device=device)
