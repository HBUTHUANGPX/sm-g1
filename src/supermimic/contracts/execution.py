"""Pure ordered robot and execution compatibility."""

from copy import deepcopy


def robot_contract(spec, layout, *, config=None, control=None):
    result = {"version": 1, "robot": spec.signature(), "layout": layout.signature()}
    if config is not None:
        result["execution"] = execution_contract(config)
        if control is not None:
            result["execution"]["control"] = control
    return result


def validate_robot_contract(
    checkpoint,
    spec,
    layout,
    *,
    config=None,
    control=None,
    allow_unbound_control=False,
    evaluation_profile=None,
    weights_only=False,
):
    expected = robot_contract(spec, layout)
    saved = checkpoint.get("robot_contract")
    enabled = bool(getattr(config, "newton_velocity_limits", False))
    if enabled and not weights_only and (saved is None or "execution" not in saved):
        raise ValueError("Checkpoint lacks a velocity-policy execution contract")
    if saved is not None:
        saved = dict(saved)
        execution = saved.pop("execution", None)
        if saved != expected:
            raise ValueError("Robot/task contract differs from checkpoint (identity, order or layout)")
        if execution is not None:
            if config is None:
                raise ValueError("Execution contract requires resolved configuration")
            stored = dict(execution)
            saved_control = stored.pop("control", None)
            current = execution_contract(config)
            if weights_only:
                stored.pop("newton_velocity_limits", None)
                current.pop("newton_velocity_limits", None)
                if saved_control is not None:
                    saved_control = dict(saved_control)
                    saved_control.pop("newton_velocity_limits", None)
                if control is not None:
                    control = dict(control)
                    control.pop("newton_velocity_limits", None)
            if stored != current:
                raise ValueError("Execution contract differs from checkpoint")
            if saved_control is not None:
                if control is None and not allow_unbound_control:
                    raise ValueError("Control contract requires native binding")
                if evaluation_profile == "full_clean":
                    saved_control = deepcopy(saved_control)
                    for row in saved_control.get("joint_controller_parameters", []):
                        for key in ("min_delay", "max_delay"):
                            if row.get(key) is not None:
                                row[key] = 0
                if control is not None and saved_control != control:
                    raise ValueError("Control contract differs from checkpoint")
        return
    raise ValueError("Checkpoint lacks a supported explicit robot/task contract")


_EXECUTION_FIELDS = (
    "hist",
    "goal_frames",
    "goal_mode",
    "wm_target_mode",
    "actor_relative_orientation",
    "recovery_enabled",
    "actuator_type",
    "max_delay",
    "self_collisions",
    "perception",
)


def execution_contract(config):
    result = {
        "task_version": 1,
        "control_version": 1,
        "physics_dt": 0.005,
        "control_dt": 0.02,
        "action_semantics": "default_q + calibration + action_scale * action; fixed servos override calibration",
        "settings": {key: getattr(config, key) for key in _EXECUTION_FIELDS},
    }
    if getattr(config, "newton_velocity_limits", False):
        result["newton_velocity_limits"] = {"version": 1, "stage": "after_velocity_before_position"}
    return result
