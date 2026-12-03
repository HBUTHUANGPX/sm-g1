"""Restore the original Trainer configuration without silently changing a run."""


def restore_run_config(checkpoint, overrides, *, small_model=None):
    config = dict(checkpoint["config"])
    robot = config.get("robot_name", "")
    if checkpoint.get("format") != "supermimic-" + robot.replace("_", "-") + "-v1":
        raise ValueError("Expected an original ManagerBased checkpoint")
    config.setdefault("newton_velocity_limits", False)
    config.setdefault("recovery_enabled", False)
    config.setdefault("self_collisions", checkpoint.get("provenance", {}).get("backend", "ovphysx") != "newton")
    if config.get("perception", False):
        raise ValueError("Expected proprioceptive configuration")
    saved_small = bool(checkpoint.get("provenance", {}).get("small_model", False))
    if small_model is not None and small_model != saved_small:
        raise ValueError("small_model differs from checkpoint architecture")
    relocatable = {"iterations", "log_dir", "device", "urdf", "robot_usd", "motion_file", "save_every", "log_every"}
    for name, value in overrides.items():
        if name not in relocatable and value != config.get(name):
            raise ValueError(f"{name} differs from checkpoint; resume preserves training settings")
        config[name] = value
    return config, saved_small


def resolve_backend(requested, checkpoint):
    saved = checkpoint.get("provenance", {}).get("backend", "ovphysx") if checkpoint else None
    backend = requested or saved or "ovphysx"
    if backend not in ("newton", "ovphysx"):
        raise ValueError(f"Unknown backend: {backend}")
    if saved is not None and backend != saved:
        raise ValueError("backend differs from checkpoint; resume preserves physics")
    return backend


# Sections constrain responsibility without introducing another config framework.
_TASK_CONFIG_FIELDS = {
    "robot": {"robot", "robot_urdf", "robot_usd", "actuator_type", "max_delay"},
    "data": {"data_root", "motion_file", "clip_limit"},
    "task": {"goal_joint_names", "tracked_body_names", "recovery_enabled", "goal_mode"},
    "algorithm": {"buffer_steps", "wm_batch", "wm_batches", "policy_batch", "horizon",
                  "warmup_steps", "critic_epochs", "critic_minibatches"},
    "execution": {"mode", "backend", "num_envs", "iterations", "log_dir", "resume",
                  "small_model", "init_weights", "save_every", "log_every", "kinematics_execution",
                  "training_execution", "fk_chunk_size", "newton_velocity_limits"},
    "evaluation": {"evaluation_profile", "evaluation_execution"},
}


def task_config_arguments(path):
    """Translate sectioned JSON to the existing CLI; explicit CLI flags win."""
    import json
    from pathlib import Path
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict) or set(payload) - set(_TASK_CONFIG_FIELDS):
        raise ValueError("Unknown task configuration section")
    result = []
    aliases = {"recovery_enabled": "recovery", "goal_joint_names": "goal-joints",
               "tracked_body_names": "tracked-bodies"}
    for section, values in payload.items():
        if not isinstance(values, dict) or set(values) - _TASK_CONFIG_FIELDS[section]:
            raise ValueError(f"Unknown or misplaced fields in {section}")
        for key, value in values.items():
            flag = aliases.get(key, key.replace("_", "-"))
            if key in ("recovery_enabled", "small_model", "newton_velocity_limits"):
                if not isinstance(value, bool):
                    raise ValueError(f"{key} must be a JSON boolean")
                result.append("--" + ("" if value else "no-") + flag)
            else:
                if value is None or isinstance(value, (dict, bool)):
                    raise ValueError(f"Invalid value for {key}")
                items = value if isinstance(value, list) else [value]
                if not items or any(isinstance(x, (list, dict, bool)) or x is None for x in items):
                    raise ValueError(f"Invalid value for {key}")
                result.extend(["--" + flag, *(str(x) for x in items)])
    return result


from ..learning.networks.factory import build_models, build_g1_models

from ..contracts.execution import robot_contract, _controller_identity, _canonical_control, validate_robot_contract, _EXECUTION_FIELDS, execution_contract

from ..envs.control_contract import control_signature

from ..runtime.preparation import resolve_inputs, validate_mdp_contract, validate_prepared_inputs

from ..runtime.provenance import input_provenance
