"""Episode-local domain randomization for ManagerBased tracking environments."""

from __future__ import annotations

import operator
from importlib import import_module

import torch

from supermimic.contracts.layouts import TaskLayout
from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG, DomainRandRangesCfg


class EpisodeRandomization:
    """Resample the paper's three context dimensions for selected episodes.

    This helper must be constructed after the interactive scene and robot are
    initialized, but before the first training reset. Construction captures the
    current material properties and torso COM pose once; it assumes those values
    are the nominal scene state and does not write them to PhysX.

    ``xi[:, 0]`` is friction, ``xi[:, 1:30]`` is the 29-joint calibration, and
    ``xi[:, 30:33]`` is the torso COM offset. Every call replaces those values
    for ``env_ids``. The COM is always rebuilt from the cached nominal pose, so
    repeated resets cannot accumulate offsets.
    """

    def __init__(
        self,
        robot,
        xi: torch.Tensor,
        torso_id: int,
        eval_mode: bool = False,
        physics_manager=None,
        *,
        layout: TaskLayout,
        ranges: DomainRandRangesCfg = DEFAULT_MDP_CFG.domain_randomization,
    ) -> None:
        self.layout = layout
        self.ranges = ranges
        if not isinstance(xi, torch.Tensor):
            raise TypeError(f"xi must be a torch.Tensor, got {type(xi).__name__}.")
        if xi.ndim != 2 or xi.shape[1] != self.layout.xi_dim:
            raise ValueError(f"xi must have shape (num_envs, 33), got {tuple(xi.shape)}.")
        try:
            torso_id = operator.index(torso_id)
        except TypeError as exc:
            raise TypeError("torso_id must be an integer body index.") from exc

        self.robot = robot
        self.xi = xi
        self.torso_id = torso_id
        self.eval_mode = bool(eval_mode)
        self.num_envs = xi.shape[0]
        self.device = xi.device

        self._warp = import_module("warp")
        self._newton_manager = physics_manager
        if physics_manager is not None:
            self._shape_properties = import_module("newton").ModelFlags.SHAPE_PROPERTIES
            model = physics_manager.get_model()
            self._newton_mu = self._warp.to_torch(robot.root_view.get_attribute("shape_material_mu", model)[:, 0])
            # MuJoCo combines contact friction using max. Ground must not mask
            # the configured robot friction range.
            shape_body = self._warp.to_torch(model.shape_body)
            ground_mu = self.ranges.evaluation.ground_friction if self.eval_mode else ranges.friction[0]
            self._warp.to_torch(model.shape_material_mu)[shape_body < 0] = ground_mu
        else:
            self._ov_material_type = None
            if hasattr(robot.root_view, "get_material_properties"):
                materials = robot.root_view.get_material_properties()
            else:
                from isaaclab_ov import tensor_types

                self._ov_material_type = tensor_types.SHAPE_FRICTION_AND_RESTITUTION
                materials = robot.root_view.get_attribute(self._ov_material_type)
            material_properties = self._warp.to_torch(materials)
            if not isinstance(material_properties, torch.Tensor):
                raise TypeError("Material properties must bridge to a torch.Tensor.")
            if (
                material_properties.ndim != 3
                or material_properties.shape[0] != self.num_envs
                or material_properties.shape[2] != 3
            ):
                raise ValueError(
                    "Material properties must have shape "
                    "(num_envs, max_shapes, 3), got "
                    f"{tuple(material_properties.shape)}."
                )
            # PhysX's material setter consumes a full CPU tensor plus selected
            # environment indices.
            self._material_properties = (
                material_properties.detach().to(device="cpu", dtype=torch.float32).contiguous().clone()
            )

        nominal_com = robot.data.body_com_pose_b.torch[:, torso_id]
        if nominal_com.ndim != 2 or nominal_com.shape[0] != self.num_envs:
            raise ValueError(f"Torso COM must have shape (num_envs, pose_dim), got {tuple(nominal_com.shape)}.")
        if nominal_com.shape[1] < 3:
            raise ValueError("Torso COM pose must contain at least xyz.")
        self._nominal_com = nominal_com.detach().clone()

    def _resolve_env_ids(self, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        if isinstance(env_ids, slice):
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)[env_ids]
        return env_ids.to(device=self.device, dtype=torch.long)

    def resample_physics(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """Sample friction and torso COM offsets and write them to the physics engine.

        Intended for IsaacLab ``mode="startup"`` events so per-environment physical
        properties are configured once at environment creation without triggering
        per-step physics model rebuilds during training resets.
        """
        env_ids = self._resolve_env_ids(env_ids)
        if env_ids.numel() == 0:
            return

        count = env_ids.numel()
        if self.eval_mode:
            self.xi[env_ids, 0] = self.ranges.evaluation.friction
            self.xi[env_ids, self.layout.com.start] = self.ranges.evaluation.com[0]
            self.xi[env_ids, self.layout.com.start + 1] = self.ranges.evaluation.com[1]
            self.xi[env_ids, self.layout.com.start + 2] = self.ranges.evaluation.com[2]
        else:
            self.xi[env_ids, 0] = torch.empty(count, dtype=self.xi.dtype, device=self.device).uniform_(
                *self.ranges.friction
            )
            com_offsets = torch.empty((count, 3), dtype=self.xi.dtype, device=self.device).uniform_()
            for axis, (lo, hi) in enumerate(self.ranges.com_ranges):
                com_offsets[:, axis].mul_(hi - lo).add_(lo)
            self.xi[env_ids, self.layout.com] = com_offsets

        self._apply_material(env_ids)
        self._apply_torso_com(env_ids)

    def resample_calibration_masked(self, reset_mask: torch.Tensor) -> None:
        """Graph-safe masked joint calibration resampling without mutating physics."""
        cal = self.xi[:, self.layout.calibration]
        if self.eval_mode:
            new_cal = torch.full_like(cal, self.ranges.evaluation.calibration)
        else:
            new_cal = torch.empty_like(cal).uniform_(-self.ranges.calibration_scale, self.ranges.calibration_scale)
        cal.copy_(torch.where(reset_mask[:, None], new_cal, cal))

    def resample_calibration(self, env_ids: torch.Tensor | slice | None) -> None:
        """Sample joint calibration offsets for selected episodes without mutating physics."""
        env_ids = self._resolve_env_ids(env_ids)
        if env_ids.numel() == 0:
            return

        count = env_ids.numel()
        if self.eval_mode:
            self.xi[env_ids, self.layout.calibration] = self.ranges.evaluation.calibration
        else:
            self.xi[env_ids, self.layout.calibration] = torch.empty(
                (count, self.layout.num_joints), dtype=self.xi.dtype, device=self.device
            ).uniform_(-self.ranges.calibration_scale, self.ranges.calibration_scale)

    def resample(self, env_ids: torch.Tensor) -> None:
        """Replace all context values and physics state for selected episodes."""
        env_ids = self._resolve_env_ids(env_ids)
        if env_ids.numel() == 0:
            return

        count = env_ids.numel()
        if self.eval_mode:
            self.xi[env_ids, 0] = self.ranges.evaluation.friction
            self.xi[env_ids, self.layout.calibration] = self.ranges.evaluation.calibration
            self.xi[env_ids, self.layout.com.start] = self.ranges.evaluation.com[0]
            self.xi[env_ids, self.layout.com.start + 1] = self.ranges.evaluation.com[1]
            self.xi[env_ids, self.layout.com.start + 2] = self.ranges.evaluation.com[2]
        else:
            self.xi[env_ids, 0] = torch.empty(count, dtype=self.xi.dtype, device=self.device).uniform_(
                *self.ranges.friction
            )
            self.xi[env_ids, self.layout.calibration] = torch.empty(
                (count, self.layout.num_joints), dtype=self.xi.dtype, device=self.device
            ).uniform_(-self.ranges.calibration_scale, self.ranges.calibration_scale)
            com_offsets = torch.empty((count, 3), dtype=self.xi.dtype, device=self.device).uniform_()
            for axis, (lo, hi) in enumerate(self.ranges.com_ranges):
                com_offsets[:, axis].mul_(hi - lo).add_(lo)
            self.xi[env_ids, self.layout.com] = com_offsets

        self._apply_material(env_ids)
        self._apply_torso_com(env_ids)

    def _apply_material(self, env_ids: torch.Tensor) -> None:
        """Write selected friction rows through PhysX's CPU material bridge."""
        if self._newton_manager is not None:
            self._newton_mu[env_ids] = self.xi[env_ids, :1]
            self._newton_manager.add_model_change(self._shape_properties)
            return
        cpu_ids = env_ids.detach().to(device="cpu", dtype=torch.int32)
        friction = self.xi[env_ids, 0].detach().to(device="cpu", dtype=torch.float32)
        selected_friction = friction[:, None]
        self._material_properties[cpu_ids.long(), :, 0] = selected_friction
        self._material_properties[cpu_ids.long(), :, 1] = selected_friction
        values = self._warp.from_torch(self._material_properties.contiguous(), dtype=self._warp.float32)
        indices = self._warp.from_torch(cpu_ids, dtype=self._warp.int32)
        if self._ov_material_type is None:
            self.robot.root_view.set_material_properties(values, indices)
        else:
            self.robot.root_view.set_attribute(self._ov_material_type, values, indices=indices)

    def _apply_torso_com(self, env_ids: torch.Tensor) -> None:
        """Rebase selected torso COM positions on the cached nominal pose."""
        coms = self._nominal_com[env_ids].clone()
        coms[:, :3].add_(self.xi[env_ids, self.layout.com])
        self.robot.set_coms_index(
            coms=coms[:, None, :],
            body_ids=[self.torso_id],
            env_ids=env_ids,
        )


__all__ = [
    "EpisodeRandomization",
]
