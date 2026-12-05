"""Explicit replay inputs; storage and cache ownership stays in ReplayBuffer."""

from __future__ import annotations

import torch

from supermimic.learning.storage.schema import PERCEPTION_FIELDS as PERCEPTION_FIELDS
from supermimic.learning.storage.schema import RECURRENT_FIELDS as RECURRENT_FIELDS
from supermimic.learning.storage.schema import Fields as Fields
from supermimic.learning.storage.schema import NoMixedReplayCandidates as NoMixedReplayCandidates
from supermimic.learning.storage.schema import NoPMGDecisionSeeds as NoPMGDecisionSeeds


def rows_for_ages(ages: torch.Tensor, *, T, ptr, size) -> torch.Tensor:
    if size == 0:
        raise RuntimeError("replay is empty; collect warmup transitions before sampling")
    # Callers construct ages from metadata-known bounds. Do not inspect age
    # values here: a tensor reduction would force a GPU/CPU synchronization.
    return (ptr - size + ages) % T


def gather(fields: tuple[str, ...], rows: torch.Tensor, envs: torch.Tensor, *, data) -> dict[str, torch.Tensor]:
    return {name: data[name][rows, envs] for name in fields}


def burnin(
    age: torch.Tensor, env: torch.Tensor, ep_step: torch.Tensor, *, _gather, _rows_for_ages, burn_in, device
) -> dict[str, torch.Tensor]:
    back = torch.arange(burn_in, 0, -1, device=device)
    available = torch.minimum(age, ep_step.long())
    valid = back[None, :] <= available[:, None]
    ages = age[:, None] - torch.minimum(back[None, :], available[:, None])
    rows = _rows_for_ages(ages)
    fields = (
        "s",
        "a",
        "a_prev",
        "xi",
        "f",
        "ep_step",
        "clean_depth",
        "scan",
        "hit",
    )
    result = _gather(fields, rows, env[:, None].expand_as(rows))
    result["mask"] = valid
    return result


def mixed_clip_mask(out, motion, *, _motion_clip_end):
    static = (out["ref_id"] >= 0) & ~out["generated_source"]
    positions = static.flatten().nonzero(as_tuple=False).flatten()
    valid = torch.ones_like(static)
    clips = torch.full_like(out["ref_id"], -1)
    if positions.numel():
        frames = out["f"].flatten()[positions]
        valid.flatten()[positions] = frames < _motion_clip_end(motion, frames)
        clips.flatten()[positions] = motion.clip_id[frames]
    if static.shape[1] > 1:
        valid[:, 1:] &= ~(static[:, 1:] & static[:, :-1]) | (clips[:, 1:] == clips[:, :-1])
    return valid.float().cumprod(1)


def motion_clip_end(motion: object, frames: torch.Tensor, *, device) -> torch.Tensor:
    clip_id = getattr(motion, "clip_id", None)
    clip_end = getattr(motion, "clip_end", None)
    if not torch.is_tensor(clip_id) or not torch.is_tensor(clip_end):
        raise TypeError("motion must expose tensor clip_id and clip_end")
    if clip_id.device != device or clip_end.device != device:
        raise RuntimeError("motion.clip_id and motion.clip_end must be on the replay device")
    if clip_id.ndim != 1 or clip_end.ndim != 1:
        raise ValueError("motion.clip_id and motion.clip_end must be rank one")
    # Tensor indexing reports invalid simulator-provided indices without a
    # scalar read; range reductions here would synchronize the hot path.
    return clip_end[clip_id[frames]]
