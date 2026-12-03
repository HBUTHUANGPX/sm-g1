"""Fixed-size GPU replay with episode-aware windows and start histories.

The storage layout is ``[time, env]``. In-place insertion avoids host transfers,
and sampling indexes the current logical age range so slots overwritten by the
ring are never presented as future states. The ring traversal follows the
reviewed MIT reference, with task-layout dimensions and stricter overwrite
clamping. Historical default dimensions remain for legacy callers.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch

from mimic_baseline.tasks.supermimic.contracts.layouts import TaskLayout
import torch.distributed as dist

from mimic_baseline.tasks.supermimic.learning.modules.perception import (
    DEPTH_SHAPE,
    HEIGHT_SCAN_DIM,
)


Fields = dict[str, tuple[tuple[int, ...], torch.dtype]]


class NoPMGDecisionSeeds(RuntimeError):
    """Warmup/replay currently contains no eligible generated decision seed."""


class NoMixedReplayCandidates(RuntimeError):
    """At least one rank cannot sample this mixed-replay update safely."""


def fields_for_layout(layout: TaskLayout) -> Fields:
    """Build the physical replay schema from explicit robot/task dimensions."""
    return {
    "s": ((layout.state_dim,), torch.float32),
    "s1": ((layout.state_dim,), torch.float32),
    "a": ((layout.action_dim,), torch.float32),
    "a_prev": ((layout.action_dim,), torch.float32),
    "xi": ((layout.xi_dim,), torch.float32),
    "f": ((), torch.long),
    "ref_id": ((), torch.long),
    "ref_phase": ((), torch.long),
    "scene_id": ((), torch.long),
    "ep_step": ((), torch.int32),
    "done": ((), torch.bool),
    }


# Compatibility export for callers that only need the default G1 schema.
FIELDS: Fields = fields_for_layout(TaskLayout())

# Perception is stored raw, never as an encoded latent: the encoder is trained
# jointly, so a latent written at collection time means something different by
# the time the window is sampled. Depth is half precision because the encoder
# input is normalized to [0, 1] anyway; the height scan is a privileged target
# in metres and keeps enough range at the same width.
#
# Both endpoints are explicit: automatic reset can replace the next row's
# observation, even though the terminal physical transition is still valid.
# At the default 189 cells, legacy perception fields occupy 7534 B/transition.
# Recurrent replay includes an extra held capture: 11683 B with physical fields, or
# 44.57 GiB at 4096 envs x 1000 steps. Budget model/physics memory separately;
# reduce buffer_steps or num_envs rather than moving replay to CPU.
# Configurable recurrent storage is 10549 + 6 * scan_dim B, plus 1 B for recovery.
PERCEPTION_FIELDS: Fields = {
    "depth": (DEPTH_SHAPE, torch.float16),
    "depth1": (DEPTH_SHAPE, torch.float16),
    "scan": ((HEIGHT_SCAN_DIM,), torch.float16),
    "scan1": ((HEIGHT_SCAN_DIM,), torch.float16),
    "hit": ((HEIGHT_SCAN_DIM,), torch.bool),
    "hit1": ((HEIGHT_SCAN_DIM,), torch.bool),
}

# Current clean endpoints are distinct from the actor's delayed images. Store
# one held noisy capture per transition; reconstruct its short queue by indexing
# history rather than duplicating the entire queue in every replay entry.
RECURRENT_FIELDS: Fields = {
    "clean_depth": (DEPTH_SHAPE, torch.float16),
    "clean_depth1": (DEPTH_SHAPE, torch.float16),
    "camera_frame": (DEPTH_SHAPE, torch.float16),
    "camera_lag": ((), torch.int32),
}
