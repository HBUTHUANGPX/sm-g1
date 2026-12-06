"""JSON MDP overrides and the v1 checkpoint extension share one schema."""

from dataclasses import asdict, fields, replace
from math import isfinite

from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG

GROUPS = ("reward", "noise", "recovery", "domain_randomization")
FLOAT32_MAX = float.fromhex("0x1.fffffep127")
FLOAT32_HALF_MIN_SUBNORMAL = 2.0**-150
INT32_MAX = 2**31 - 1
THRESHOLDS = ("term_height", "term_tilt")


def number(value, name):
    if type(value) not in (int, float):
        raise ValueError(f"{name} requires a finite number")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} requires a finite number") from error
    if not isfinite(value):
        raise ValueError(f"{name} requires a finite number")
    return value


def pair(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} requires a pair")
    lo, hi = (number(x, name) for x in value)
    if lo > hi:
        raise ValueError(f"{name} requires ordered bounds")
    return lo, hi


def check_float32_span(lo, hi, name):
    if max(abs(lo), abs(hi), hi - lo) > FLOAT32_MAX:
        raise ValueError(f"{name} exceeds the float32 sampling range")


def check_float32_divisor(value, name):
    if not FLOAT32_HALF_MIN_SUBNORMAL < value <= FLOAT32_MAX:
        raise ValueError(f"{name} requires a positive finite float32 divisor")


def update_mdp(base, changes):
    if not isinstance(changes, dict) or set(changes).difference(GROUPS):
        raise ValueError("Unknown or invalid mdp group")
    groups = {}
    for group, entries in changes.items():
        old = getattr(base, group)
        if not isinstance(entries, dict) or set(entries).difference(f.name for f in fields(old)):
            raise ValueError(f"Unknown or invalid mdp.{group} fields")
        values = {}
        for name, raw in entries.items():
            if name == "tracking_groups":
                if not isinstance(raw, (tuple, list)) or tuple(raw) != DEFAULT_MDP_CFG.recovery.tracking_groups:
                    raise ValueError("Unsupported tracking_groups order")
                value = tuple(raw)
            elif name == "friction":
                value = pair(raw, name)
                if value[0] < 0 or value[0] == value[1]:
                    raise ValueError("friction requires distinct nonnegative bounds")
                check_float32_span(*value, name)
                check_float32_divisor((value[1] - value[0]) * 0.5, name)
            elif name == "com_ranges":
                if not isinstance(raw, (tuple, list)) or len(raw) != 3:
                    raise ValueError("com_ranges requires three pairs")
                value = tuple(pair(axis, name) for axis in raw)
                for lo, hi in value:
                    check_float32_span(lo, hi, name)
            else:
                value = number(raw, name)
                if name == "term_height" and value <= 0:
                    raise ValueError("term_height must be positive")
                if group == "noise" or name in ("term_tilt", "ground_clearance", "endpoint_threshold"):
                    if value < 0:
                        raise ValueError(f"{name} must be nonnegative")
                elif name in ("reset_probability", "soft_limit_factor"):
                    if not 0 <= value <= 1:
                        raise ValueError(f"{name} must lie in [0, 1]")
                elif group in ("domain_randomization", "recovery") and value <= 0:
                    raise ValueError(f"{name} must be positive")
                if name in ("calibration_scale", "com_scale"):
                    check_float32_divisor(value, name)
                if name == "calibration_scale":
                    check_float32_span(-value, value, name)
            values[name] = value
        groups[group] = replace(old, **values)
    result = replace(base, **groups)
    ratio = result.recovery.protection_seconds / result.timing.control_dt
    if not isfinite(ratio) or not 1 <= round(ratio) <= INT32_MAX:
        raise ValueError("protection_seconds requires a positive int32 control step count")
    return result


def checkpoint_mdp(checkpoint):
    flat = {name: checkpoint["config"][name] for name in THRESHOLDS if name in checkpoint["config"]}
    base = update_mdp(DEFAULT_MDP_CFG, {"reward": flat})
    if "mdp" not in checkpoint:
        return base
    extension = checkpoint["mdp"]
    if not isinstance(extension, dict) or type(extension.get("version")) is not int or extension["version"] != 1:
        raise ValueError("Unsupported mdp checkpoint version")
    cfg = update_mdp(base, {key: value for key, value in extension.items() if key != "version"})
    if any(getattr(cfg.reward, name) != value for name, value in flat.items()):
        raise ValueError("Checkpoint mdp reward thresholds contradict flat config")
    return cfg


def mdp_extension(cfg):
    if cfg.timing != DEFAULT_MDP_CFG.timing:
        raise ValueError("Custom MDP timing is unsupported")
    if cfg == DEFAULT_MDP_CFG:
        return {}
    groups = {
        name: asdict(getattr(cfg, name)) for name in GROUPS if getattr(cfg, name) != getattr(DEFAULT_MDP_CFG, name)
    }
    update_mdp(DEFAULT_MDP_CFG, groups)
    return {"version": 1, **groups}
