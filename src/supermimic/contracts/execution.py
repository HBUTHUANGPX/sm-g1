"""Pure ordered robot and execution compatibility."""

from copy import deepcopy

from supermimic.tasks.tracking.configuration import DEFAULT_TIMING_CFG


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
    saved = checkpoint.get("robot_contract")
    enabled = bool(getattr(config, "newton_velocity_limits", False))
    if enabled and not weights_only and (saved is None or "execution" not in saved):
        raise ValueError("Checkpoint lacks a velocity-policy execution contract")
    execution = _validate_morphology(saved, spec, layout)
    if execution is None:
        return
    saved_control = _validate_execution(execution, config, weights_only=weights_only)
    _validate_control(
        saved_control, control, allow_unbound=allow_unbound_control,
        evaluation_profile=evaluation_profile, weights_only=weights_only,
    )


def _validate_morphology(saved, spec, layout):
    if saved is None:
        raise ValueError("Checkpoint lacks a supported explicit robot/task contract")
    morphology = dict(saved)
    execution = morphology.pop("execution", None)
    if morphology != robot_contract(spec, layout):
        raise ValueError("Robot/task contract differs from checkpoint (identity, order or layout)")
    return execution


def _validate_execution(execution, config, *, weights_only):
    if config is None:
        raise ValueError("Execution contract requires resolved configuration")
    stored = dict(execution)
    saved_control = stored.pop("control", None)
    current = execution_contract(config)
    if weights_only:
        stored.pop("newton_velocity_limits", None)
        current.pop("newton_velocity_limits", None)
    if stored != current:
        raise ValueError("Execution contract differs from checkpoint")
    return saved_control


def _validate_control(saved, current, *, allow_unbound, evaluation_profile, weights_only):
    if saved is None:
        return
    if current is None and not allow_unbound:
        raise ValueError("Control contract requires native binding")
    saved = deepcopy(saved)
    if weights_only:
        saved.pop("newton_velocity_limits", None)
        if current is not None:
            current = dict(current)
            current.pop("newton_velocity_limits", None)
    if evaluation_profile == "full_clean":
        for row in saved.get("joint_controller_parameters", []):
            for key in ("min_delay", "max_delay"):
                if row.get(key) is not None:
                    row[key] = 0
    if current is not None and saved != current:
        raise ValueError("Control contract differs from checkpoint")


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
        "physics_dt": DEFAULT_TIMING_CFG.physics_dt,
        "control_dt": DEFAULT_TIMING_CFG.control_dt,
        "action_semantics": "default_q + calibration + action_scale * action; fixed servos override calibration",
        "settings": {key: getattr(config, key) for key in _EXECUTION_FIELDS},
    }
    if getattr(config, "newton_velocity_limits", False):
        result["newton_velocity_limits"] = {"version": 1, "stage": "after_velocity_before_position"}
    return result
