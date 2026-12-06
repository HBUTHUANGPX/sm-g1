"""Versioned Newton/MuJoCo-Warp integration adapter; no dependency mutation.

Joint speed limits are read live from Newton. Free-root speed limits are
world-space linear/angular vector norms, not all-link/depenetration limits.
Nonfinite solver output is deliberately preserved for health diagnostics.
"""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from types import FunctionType

import newton
import numpy as np
import warp as wp
from mujoco_warp._src import forward
from newton.solvers import SolverMuJoCo

from supermimic.envs.physics.newton_advance import advance

POLICY_VERSION = 1
# Exact integration ABI used by the pinned runtime; audit before updating.
FORWARD_SHA256 = "7b7ffa3d914b6adf65f228261e207998d5bed1e59d4fb17f5bc6ac796aacf490"


@wp.kernel
def _clip_scalar(qvel: wp.array2d[float], indices: wp.array2d[int], limits: wp.array[float]):
    world, dof = wp.tid()
    index = indices[world, dof]
    value = qvel[world, dof]
    if index >= 0 and wp.isfinite(value):
        bound = limits[index]
        # Invalid live updates must surface, rather than silently disabling a cap.
        if bound <= 0.0 or wp.isnan(bound):
            qvel[world, dof] = wp.nan
        elif wp.abs(value) > bound:
            qvel[world, dof] = wp.clamp(value, -bound, bound)


@wp.kernel
def _clip_root(qvel: wp.array2d[float], starts: wp.array[int], limits: wp.array2d[wp.vec2]):
    world, root = wp.tid()
    start = starts[root]
    for group in range(2):
        offset = start + group * 3
        v = wp.vec3(qvel[world, offset], qvel[world, offset + 1], qvel[world, offset + 2])
        # Scale first to avoid overflow while computing a norm.
        scale = wp.max(wp.abs(v[0]), wp.max(wp.abs(v[1]), wp.abs(v[2])))
        bound = limits[world, root][group]
        if wp.isfinite(scale) and scale > 0.0:
            unit = v / scale
            length = wp.length(unit)
            if scale > bound / length:
                v = unit * (bound / length)
                qvel[world, offset] = v[0]
                qvel[world, offset + 1] = v[1]
                qvel[world, offset + 2] = v[2]


def _bind(function, **overrides):
    """Clone Python dispatch only; never modify upstream module globals."""
    source = inspect.unwrap(function)
    result = FunctionType(
        source.__code__, dict(source.__globals__, **overrides), source.__name__, source.__defaults__, source.__closure__
    )
    result.__kwdefaults__ = source.__kwdefaults__
    return result


class VelocityLimitedMuJoCo(SolverMuJoCo):
    def __init__(self, model, *, root_velocity_limits=None, **kwargs):
        if kwargs.get("use_mujoco_cpu", False):
            raise ValueError("velocity limits require the MuJoCo-Warp GPU solver")
        if kwargs.get("integrator", "implicitfast") not in ("euler", "implicit", "implicitfast"):
            raise ValueError("unsupported velocity-limit integrator")
        if hashlib.sha256(Path(forward.__file__).read_bytes()).hexdigest() != FORWARD_SHA256:
            raise RuntimeError("MuJoCo-Warp integration ABI changed; audit velocity-limit adapter")
        values = model.joint_velocity_limit.numpy()
        if np.any(np.isnan(values) | (values <= 0)):
            raise ValueError("joint velocity limits must be positive or +inf")
        super().__init__(model, **kwargs)
        if self.mjw_model.opt.integrator not in (
            forward.IntegratorType.EULER,
            forward.IntegratorType.IMPLICIT,
            forward.IntegratorType.IMPLICITFAST,
        ):
            raise ValueError("unsupported resolved velocity-limit integrator")
        self._configure_velocity_limits(root_velocity_limits or {})

        def limited_advance(m, d, qacc, qvel=None):
            if qvel is not None:
                raise ValueError("alternate integration velocity is unsupported")
            advance(m, d, qacc, self._limit_velocity)

        self._limited_step = _bind(
            forward.step,
            euler=_bind(forward.euler, _advance=limited_advance),
            implicit=_bind(forward.implicit, _advance=limited_advance),
        )

    def _configure_velocity_limits(self, roots):
        model = self.model
        worlds = model.joint_world.numpy()
        starts = model.joint_qd_start.numpy()
        dims = model.joint_dof_dim.numpy().sum(axis=1)
        types = model.joint_type.numpy()
        children = model.joint_child.numpy()
        nworld = self.mjw_data.nworld
        # Global dynamic entities would be duplicated by the solver template.
        if nworld > 1 and np.any((worlds < 0) & (dims > 0)):
            raise ValueError("global dynamic joints are unsupported with replicated velocity limits")
        template = np.flatnonzero((worlds == 0) | (worlds < 0)) if nworld > 1 else np.arange(model.joint_count)
        mjstarts = self.mj_qd_start.numpy()
        if len(template) != len(mjstarts):
            raise ValueError("velocity-limit template mapping mismatch")
        index = np.full((nworld, self.mj_model.nv), -1, dtype=np.int32)
        covered = np.zeros(index.shape, dtype=bool)
        root_starts, root_bounds = [], []
        world_joints = [np.flatnonzero(worlds == w) for w in range(nworld)]
        for k, j in enumerate(template):
            dim, mjstart = int(dims[j]), int(mjstarts[k])
            if dim == 0:
                continue
            if mjstart < 0:
                raise ValueError("loop joint velocity mapping is unsupported")
            mapped = (
                [j]
                if nworld == 1
                else [world_joints[w][np.flatnonzero(world_joints[0] == j)[0]] for w in range(nworld)]
            )
            bounds = []
            for w, actual in enumerate(mapped):
                if dims[actual] != dim or types[actual] != types[j]:
                    raise ValueError("heterogeneous velocity mapping is unsupported")
                if covered[w, mjstart : mjstart + dim].any():
                    raise ValueError("duplicate velocity mapping")
                covered[w, mjstart : mjstart + dim] = True
                if types[j] == newton.JointType.FREE:
                    if dim != 6:
                        raise ValueError("invalid free-joint velocity mapping")
                    bounds.append(roots.get(int(children[actual]), (np.inf, np.inf)))
                else:
                    index[w, mjstart : mjstart + dim] = np.arange(starts[actual], starts[actual] + dim)
            if types[j] == newton.JointType.FREE:
                root_starts.append(mjstart)
                root_bounds.append(bounds)
        if not covered.all():
            raise ValueError("incomplete velocity mapping")
        limits = (
            np.asarray(root_bounds, dtype=np.float32).reshape(len(root_starts), nworld, 2).transpose(1, 0, 2).copy()
        )
        if np.any(np.isnan(limits) | (limits <= 0)):
            raise ValueError("root velocity limits must be positive or +inf")
        self._velocity_indices = wp.array(index, dtype=int, device=model.device)
        self._root_starts = wp.array(root_starts, dtype=int, device=model.device)
        self._root_limits = wp.array(limits, dtype=wp.vec2, device=model.device)
        self.velocity_limit_policy = {
            "version": POLICY_VERSION,
            "joint_limits": "live Newton joint_velocity_limit",
            "root_limits": limits.tolist(),
            "root_units": ["m/s", "rad/s"],
        }

    def _limit_velocity(self, m, d):
        wp.launch(
            _clip_scalar,
            dim=(d.nworld, m.nv),
            inputs=[d.qvel, self._velocity_indices, self.model.joint_velocity_limit],
            device=self.model.device,
        )
        if self._root_starts.shape[0]:
            wp.launch(
                _clip_root,
                dim=(d.nworld, self._root_starts.shape[0]),
                inputs=[d.qvel, self._root_starts, self._root_limits],
                device=self.model.device,
            )

    def _mujoco_warp_step(self):
        self._limited_step(self.mjw_model, self.mjw_data)
