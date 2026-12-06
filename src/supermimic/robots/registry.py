"""Lazy built-in robot registration and public registry API."""

from supermimic.robots.preset import RobotPreset

_PREFIX = "supermimic.robots."
_PRESETS = {
    name: RobotPreset(_PREFIX + name + ".specification:configured_spec", _PREFIX + name + ".asset:configured_asset",
                      default_actuator_type="delayed_torque_speed" if name == "rxp2" else "delayed_pd")
    for name in ("g1", "rxp2")
}
_PRESETS["g1"] = RobotPreset(
    _PRESETS["g1"].spec_factory,
    _PRESETS["g1"].asset_factory,
    "supermimic.robots.g1.data:prepare_inputs",
    validation_factory="supermimic.robots.g1.specification:validation_options",
    resources_factory="supermimic.robots.g1.data:resources",
    catalog_factory="supermimic.robots.g1.data:source_steps",
)
_PRESETS["rx_p2"] = _PRESETS["rxp2"]
_PRESETS["synthetic"] = RobotPreset(
    _PREFIX + "synthetic.specification:configured_spec", _PREFIX + "synthetic.asset:configured_asset", _PREFIX + "synthetic.data:prepare_inputs",
    resources_factory=_PREFIX + "synthetic.data:resources",
)


def register_robot(name, preset):
    if not name or name in _PRESETS or not isinstance(preset, RobotPreset):
        raise ValueError(f"Invalid or duplicate robot registration: {name}")
    _PRESETS[name] = preset


def get_robot(name):
    try:
        return _PRESETS[name]
    except KeyError:
        raise ValueError(f"Unknown robot preset {name!r}; register its factories first") from None
