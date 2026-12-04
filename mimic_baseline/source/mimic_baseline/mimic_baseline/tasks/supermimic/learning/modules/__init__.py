"""Domain model modules with lazy exports.

Importing an optional subpackage such as ``modules.perception`` must not
construct or import the heavier policy/world-model modules. The lazy facade
keeps the convenient package-level API without coupling optional branches to
training dependencies.
"""

from importlib import import_module

_EXPORTS = {
    "Policy": (".policy", "Policy"),
    "DepthPolicy": (".perception.modules", "DepthPolicy"),
    "Critic": (".critic", "Critic"),
    "HeightCritic": (".perception.modules", "HeightCritic"),
    "WorldModel": (".world_model", "WorldModel"),
    "RecurrentWorldModel": (".perception.modules", "RecurrentWorldModel"),
    "IDENTITY_6D": (".world_model", "IDENTITY_6D"),
}
__all__ = list(_EXPORTS)


def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(name) from exc
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
