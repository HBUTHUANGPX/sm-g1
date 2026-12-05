"""Native environment control snapshot, outside the learning hot path."""

import re

from supermimic.contracts.execution import _controller_identity


def control_signature(env):
    """Nominal controller ABI, resolved by joint name outside every hot path."""

    spec = env.mdp.kin.spec
    aliases = {
        "stiffness": ("stiffness",),
        "damping": ("damping",),
        "armature": ("armature",),
        "actuator_effort_limit": ("actuator_effort_limit", "effort_limit"),
        "actuator_velocity_limit": ("actuator_velocity_limit", "velocity_limit"),
        "joint_effort_limit": ("joint_effort_limit", "effort_limit_sim"),
        "joint_velocity_limit": ("joint_velocity_limit", "velocity_limit_sim"),
        "static_friction": ("static_friction", "friction"),
        "dynamic_friction": ("dynamic_friction",),
        "viscous_friction": ("viscous_friction",),
        "min_delay": ("min_delay",),
        "max_delay": ("max_delay",),
    }
    rows = []
    for name in spec.joint_names:
        matches = [
            a
            for a in env.cfg.scene.robot.actuators.values()
            if any(re.fullmatch(pattern, name) for pattern in a.joint_names_expr)
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one controller for {name}")
        values = {}
        cls = getattr(matches[0], "class_type", None)
        kind = f"{cls.__module__}.{cls.__qualname__}" if isinstance(cls, type) else str(cls)
        values["controller"] = _controller_identity(kind)
        for key, alternatives in aliases.items():
            value = next(
                (getattr(matches[0], name) for name in alternatives if getattr(matches[0], name, None) is not None),
                None,
            )
            if isinstance(value, dict):
                candidates = [v for pattern, v in value.items() if re.fullmatch(pattern, name)]
                if len(candidates) != 1:
                    raise ValueError(f"Ambiguous {key} for {name}")
                value = candidates[0]
            values[key] = value
        rows.append(values)
    result = {
        "default_q": env.default_q.detach().cpu().tolist(),
        "action_scale": env.action_scale.detach().cpu().tolist(),
        "joint_controller_parameters": rows,
    }
    if getattr(env.cfg, "backend", None) == "newton" and getattr(env.cfg, "newton_velocity_limits", False):
        from isaaclab_newton.physics.newton_manager import NewtonManager

        policy = NewtonManager._solver.velocity_limit_policy
        roots = policy["root_limits"]
        if roots and any(row != roots[0] for row in roots):
            raise ValueError("Per-world root velocity limits cannot share a checkpoint contract")
        joint_ids = env.command_manager.get_term("motion").joint_ids
        bounds = env.scene["robot"].data.joint_vel_limits.torch[:, joint_ids]
        if not (bounds == bounds[:1]).all():
            raise ValueError("Per-world joint velocity limits cannot share a checkpoint contract")
        result["newton_velocity_limits"] = {
            "version": policy["version"],
            "root_units": policy["root_units"],
            "root_limits": roots[0] if roots else [],
            "joint_limits": bounds[0].detach().cpu().tolist(),
        }
    return result
