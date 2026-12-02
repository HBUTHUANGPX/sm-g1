"""G1-specific acceptance requirements layered on common native checks."""
from .native import check_environment
from .native import check_recovery_environment as _check_recovery

def check_recovery_environment(env):
    return _check_recovery(env, require_self_contacts=True, expected_armature=.03)
