"""Optional perception and recurrent branches for SuperMimic.

The native ManagerBased workflow is proprioceptive. These modules remain
available for legacy perception checkpoints and tests, but are isolated from
the core policy, critic, world-model and algorithm packages.
"""

from . import encoders as _encoders
from .encoders import *
from .losses import cap_decoder_physics_gradients

__all__ = [*_encoders.__all__, "cap_decoder_physics_gradients"]
