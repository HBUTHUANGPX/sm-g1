"""Compatibility alias; canonical implementation: envs.manager_based."""

import sys as _sys
from importlib import import_module as _import_module

_target = _import_module("supermimic.envs.manager_based")
globals().update({name: value for name, value in vars(_target).items() if not name.startswith("__")})
_sys.modules[__name__] = _target
