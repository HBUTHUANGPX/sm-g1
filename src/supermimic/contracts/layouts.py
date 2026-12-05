"""Tensor layouts for the existing proprioceptive tracking representation.

Widths depend on both morphology and task selections. Indices are canonical,
not simulator or source-file order. No torch/simulator import is required.
"""

from dataclasses import dataclass, replace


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
        return 15 + 2 * self.num_joints

    @property
    def invariant_dim(self):
        return 13 + 2 * self.num_joints

    @property
    def obs_dim(self):
        return 6 + 2 * self.num_joints + self.action_dim

    @property
    def xi_dim(self):
        return 4 + self.num_joints

    @property
    def goal_dim(self):
        return self.goal_width("reference")

    def goal_width(self, mode):
        if mode not in ("reference", "state_relative"):
            raise ValueError(f"Unknown goal mode: {mode}")
        return (15 if mode == "reference" else 6) + 2 * len(self.goal_indices)

    @property
    def critic_dim(self):
        return self.invariant_dim + self.num_joints + 3 * self.num_bodies + 9 + self.xi_dim

    @property
    def joint_pos(self):
        return slice(15, 15 + self.num_joints)

    @property
    def joint_vel(self):
        return slice(15 + self.num_joints, self.state_dim)

    @property
    def calibration(self):
        return slice(1, 1 + self.num_joints)

    @property
    def com(self):
        return slice(1 + self.num_joints, self.xi_dim)

    @property
    def wm_error_floor(self):
        return (
            (3e-3,) * 3
            + (5e-3,) * 6
            + (2e-2,) * 3
            + (5e-2,) * 3
            + (3e-3,) * self.num_joints
            + (5e-2,) * self.num_joints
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
