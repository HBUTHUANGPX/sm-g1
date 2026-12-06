"""Optional perception and recurrent branches for SuperMimic.

The native ManagerBased workflow is proprioceptive. These modules remain
available for legacy perception checkpoints and tests, but are isolated from
the core policy, critic, world-model and algorithm packages.
"""

from supermimic.learning.modules.perception.encoders import (
    DepthDecoder,
    DepthEncoder,
    HeightEncoder,
    HeightScanDecoder,
    Perception,
    RecurrentPerception,
    depth_features,
    height_scan_orientation,
    height_scan_shape,
)
from supermimic.learning.modules.perception.losses import cap_decoder_physics_gradients

__all__ = [
    "DepthDecoder",
    "DepthEncoder",
    "HeightEncoder",
    "HeightScanDecoder",
    "Perception",
    "RecurrentPerception",
    "depth_features",
    "height_scan_orientation",
    "height_scan_shape",
    "cap_decoder_physics_gradients",
]
