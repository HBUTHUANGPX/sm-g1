"""IsaacLab extension point for shared, opt-in Newton integration limits."""

import math

import numpy as np
from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
from newton.solvers import SolverMuJoCo

from supermimic.envs.physics.newton_velocity import VelocityLimitedMuJoCo


def root_limits_from_stage(model):
    import newton
    from isaaclab.sim import get_current_stage
    from pxr import UsdGeom

    stage = get_current_stage()
    # Newton's stage import uses metres; these authored attributes use stage units.
    metres = UsdGeom.GetStageMetersPerUnit(stage)
    result = {}
    kinds = model.joint_type.numpy()
    children = model.joint_child.numpy()
    worlds = model.joint_world.numpy()
    template = np.flatnonzero(worlds == 0)
    for j in np.flatnonzero(kinds == newton.JointType.FREE):
        body = int(children[j])
        prim = stage.GetPrimAtPath(model.body_label[body])
        if not prim.IsValid() and worlds[j] > 0:
            # Newton clones the model without materializing each USD environment.
            # The solver requires identical world topology; use its template order.
            members = np.flatnonzero(worlds == worlds[j])
            ordinal = int(np.flatnonzero(members == j)[0])
            if len(members) != len(template) or kinds[template[ordinal]] != kinds[j]:
                raise ValueError("Cannot map cloned root to its USD template")
            source_body = int(children[template[ordinal]])
            prim = stage.GetPrimAtPath(model.body_label[source_body])
        if not prim.IsValid():
            raise ValueError(
                f"Cannot resolve free-root velocity attributes from the USD stage: {model.body_label[body]!r}"
            )
        values = []
        for name, scale in (("maxLinearVelocity", metres), ("maxAngularVelocity", math.pi / 180.0)):
            attr = prim.GetAttribute("physxRigidBody:" + name)
            value = attr.Get() if attr.IsValid() else None
            values.append(float(value) * scale if value is not None else math.inf)
        result[body] = tuple(values)
    return result


class NewtonVelocityLimitedMJWarpManager(NewtonMJWarpManager):
    @classmethod
    def _create_solver(cls, model, solver_cfg):
        kwargs = cls._filter_solver_kwargs(SolverMuJoCo, solver_cfg)
        kwargs.pop("ls_parallel", None)
        return VelocityLimitedMuJoCo(model, root_velocity_limits=root_limits_from_stage(model), **kwargs)
