"""Optional perception and recurrent branches for SuperMimic.

The native ManagerBased workflow is proprioceptive. These modules remain
available for legacy perception checkpoints and tests, but are isolated from
the core policy, critic, world-model and algorithm packages.
"""

from supermimic.learning.modules.perception.encoders import (
    CLEAN_DEPTH_CLIP_M,
    DEPTH_CHANNELS,
    DEPTH_CLIP_M,
    DEPTH_SHAPE,
    HEIGHT_SCAN_CLIP_M,
    HEIGHT_SCAN_DIM,
    HEIGHT_SCAN_RESOLUTION,
    HEIGHT_SCAN_SHAPE,
    HEIGHT_SCAN_SIZE,
    INVALID_DEPTH,
    LATENT_DIM,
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
    "CLEAN_DEPTH_CLIP_M",
    "DEPTH_CHANNELS",
    "DEPTH_CLIP_M",
    "DEPTH_SHAPE",
    "HEIGHT_SCAN_CLIP_M",
    "HEIGHT_SCAN_DIM",
    "HEIGHT_SCAN_RESOLUTION",
    "HEIGHT_SCAN_SHAPE",
    "HEIGHT_SCAN_SIZE",
    "INVALID_DEPTH",
    "LATENT_DIM",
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
