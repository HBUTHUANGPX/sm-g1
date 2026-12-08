"""Residual joint actions and explicit fixed-servo PD targets."""

from __future__ import annotations

import torch
from isaaclab.managers.action_manager import ActionTerm


class ResidualJointPositionAction(ActionTerm):
    """q_target = q_default + calibration + scale * action on ordered policy joints."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._robot = env.scene[cfg.asset_name]
        self._command = env.command_manager.get_term("motion")
        self.layout = self._command.layout
        # Prefix actions retain the original view/in-place execution. Arbitrary
        # selections use cached device indices and explicit assignment.
        indices = self.layout.action_indices
        self._active = (
            slice(0, len(indices))
            if indices == tuple(range(len(indices)))
            else torch.tensor(indices, device=self.device)
        )
        self._fixed = tuple(i for i in range(self.layout.num_joints) if i not in indices)
        self._fixed_idx = torch.tensor(self._fixed, dtype=torch.long, device=self.device)
        self._fixed_default_q = self._command.default_q[self._fixed_idx]
        self._raw_actions = torch.zeros(self.num_envs, cfg.action_dim, device=self.device)
        self._targets = self._command.default_q.expand(self.num_envs, -1).clone()

    @property
    def action_dim(self):
        return self.cfg.action_dim

    @property
    def raw_actions(self):
        return self._raw_actions

    @property
    def processed_actions(self):
        return self._targets[:, self._active]

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        self._targets.copy_(self._command.default_q + self._env.xi[:, self.layout.calibration])
        if isinstance(self._active, slice):
            self._targets[:, self._active].add_(self._env.action_scale * actions)
        else:
            self._targets[:, self._active] = self._targets[:, self._active] + self._env.action_scale * actions
        if self._fixed:
            self._targets[:, self._fixed_idx] = self._fixed_default_q

    def apply_actions(self):
        # Also write the neck target each substep; an initial pose alone does
        # not configure a PD target in IsaacLab.
        self._robot.set_joint_position_target_index(
            target=self._targets,
            joint_ids=self._command.joint_ids,
            env_ids=None,
        )

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[ids] = 0.0
        self._targets[ids] = self._command.default_q + self._env.xi[ids, self.layout.calibration]
        if self._fixed:
            rows = self._targets[ids].clone()
            rows[:, self._fixed_idx] = self._fixed_default_q
            self._targets[ids] = rows

    def reset_masked(self, reset_mask: torch.Tensor):
        m = reset_mask[:, None]
        self._raw_actions.copy_(torch.where(m, 0.0, self._raw_actions))
        reset_t = self._command.default_q + self._env.xi[:, self.layout.calibration]
        if self._fixed:
            reset_t = reset_t.clone()
            reset_t[:, self._fixed_idx] = self._fixed_default_q
        self._targets.copy_(torch.where(m, reset_t, self._targets))
