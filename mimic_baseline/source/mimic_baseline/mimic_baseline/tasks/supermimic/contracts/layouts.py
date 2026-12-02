"""Tensor layouts for the existing proprioceptive tracking representation.

Widths depend on both morphology and task selections. Indices are canonical,
not simulator or source-file order. No torch/simulator import is required.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class TaskLayout:
    num_joints: int = 29
    action_indices: tuple[int, ...] = tuple(range(27))
    num_bodies: int = 14
    goal_indices: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.num_joints <= 0 or self.num_bodies <= 0:
            raise ValueError('Joint and tracked body counts must be positive')
        if self.goal_indices is None:
            object.__setattr__(self, 'goal_indices', self.action_indices)
        for indices in (self.action_indices, self.goal_indices):
            if not indices or len(set(indices)) != len(indices) or any(
                isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < self.num_joints for i in indices
            ):
                raise ValueError('Joint selection must be unique, nonempty and in range')

    @property
    def action_dim(self): return len(self.action_indices)
    @property
    def state_dim(self): return 15 + 2 * self.num_joints
    @property
    def invariant_dim(self): return 13 + 2 * self.num_joints
    @property
    def obs_dim(self): return 6 + 2 * self.num_joints + self.action_dim
    @property
    def xi_dim(self): return 4 + self.num_joints
    @property
    def goal_dim(self): return self.goal_width('reference')
    def goal_width(self, mode):
        if mode not in ('reference', 'state_relative'):
            raise ValueError(f'Unknown goal mode: {mode}')
        return (15 if mode == 'reference' else 6) + 2 * len(self.goal_indices)
    @property
    def critic_dim(self): return self.invariant_dim + self.num_joints + 3*self.num_bodies + 9 + self.xi_dim
    @property
    def joint_pos(self): return slice(15, 15 + self.num_joints)
    @property
    def joint_vel(self): return slice(15 + self.num_joints, self.state_dim)
    @property
    def calibration(self): return slice(1, 1 + self.num_joints)
    @property
    def com(self): return slice(1 + self.num_joints, self.xi_dim)
    @property
    def wm_error_floor(self):
        return (3e-3,)*3 + (5e-3,)*6 + (2e-2,)*3 + (5e-2,)*3 + (3e-3,)*self.num_joints + (5e-2,)*self.num_joints

    def signature(self):
        return dict(version=1, num_joints=self.num_joints, action_indices=list(self.action_indices),
                    goal_indices=list(self.goal_indices), num_bodies=self.num_bodies,
                    representation='root_rot6d_proprio_v1', xi='friction_calibration_com_v1')

    @classmethod
    def from_kinematics(cls, kin):
        n = len(kin.joint_names) if hasattr(kin, 'joint_names') else len(kin.q_lo)
        actions = tuple(getattr(kin, 'action_indices', range(getattr(kin, 'action_dim', 27))))
        return cls(n, actions, len(getattr(kin, 'tracked_body_names', range(14))))
