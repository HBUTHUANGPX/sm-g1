"""Explicit replay inputs; storage and cache ownership stays in ReplayBuffer."""
from __future__ import annotations
import torch
import torch.distributed as dist
from .schema import Fields, FIELDS, PERCEPTION_FIELDS, RECURRENT_FIELDS, NoPMGDecisionSeeds, NoMixedReplayCandidates

def weighted_logical(B: int, kind: str, window: int, motion: object, probabilities: torch.Tensor, generator: torch.Generator | None, *, _generation, _motion_clip_end, _rows_for_ages, _sampling_cache, burn_in, camera_capacity, data, device, distributed, recurrent, sampling_metrics, size) -> tuple[torch.Tensor, torch.Tensor]:
    "Draw logical row/env indices from a cached, density-corrected CDF.\n\n        Callers pass validated actor p or WM 0.8*p + 0.2/num_bins. Unsupported\n        mass is measured before renormalization, globally under DDP. A second\n        bin-space projection caps each rank's actual proposal. Cached bin\n        importance weights recover the global target after DDP averaging.\n        "
    if (
        not torch.is_tensor(probabilities)
        or probabilities.ndim != 1
        or probabilities.numel() == 0
    ):
        raise ValueError("bin_probabilities must be a nonempty rank-one tensor")
    if probabilities.device != device:
        raise RuntimeError("bin_probabilities must be on the replay device")
    frame_bin = getattr(motion, "frame_bin", None)
    if (
        not torch.is_tensor(frame_bin)
        or frame_bin.ndim != 1
        or frame_bin.dtype != torch.long
    ):
        raise TypeError("motion must expose a rank-one long tensor frame_bin")
    if frame_bin.device != device:
        raise RuntimeError("motion.frame_bin must be on the replay device")
    if probabilities.numel() != motion.num_bins:
        raise ValueError("bin_probabilities must have motion.num_bins entries")
    references = (probabilities, frame_bin, motion.clip_id, motion.clip_end)
    # Inference tensors have no mutation counter: never reuse their CDF.
    versions = tuple(
        None if value.is_inference() else value._version for value in references
    )
    key = (
        _generation,
        window,
        recurrent,
        burn_in,
        camera_capacity,
        distributed,
        tuple(id(value) for value in references),
        versions,
    )
    cached = _sampling_cache.get(kind)
    if cached is not None and cached[0] == key and None not in versions:
        cdf = cached[1]
        importance_per_bin = cached[3]
    else:
        _sampling_cache.pop(kind, None)
        prefix = f"Sampling/{'wm' if kind == 'windows' else 'actor'}"
        q = probabilities.to(torch.float64)
        q = q / q.sum()
        ages = torch.arange(size - window + 1, device=device)
        rows = _rows_for_ages(ages)
        frames = data["f"][rows]
        eligible = frames < _motion_clip_end(motion, frames)
        if recurrent:
            episode_steps = data["ep_step"][rows]
            required = (
                burn_in
                if kind == "windows"
                else max(burn_in, camera_capacity - 1)
            )
            eligible &= (episode_steps <= ages[:, None]) | (
                ages[:, None] >= required
            )
        bins = frame_bin[frames].flatten()
        valid = eligible.flatten().to(torch.float64)
        local_counts = torch.zeros_like(q).scatter_add_(0, bins, valid)
        local_count = local_counts.sum()
        counts = local_counts
        world_size = 1
        if distributed:
            world_size = dist.get_world_size()
            counts = local_counts.clone()
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        supported = counts > 0
        target = q * supported
        supported_mass = target.sum()
        count = counts.sum()
        sampling_metrics.update(
            {
                f"{prefix}_unsupported_mass": (q * ~supported).sum(),
                f"{prefix}_eligible_candidates": local_count,
                f"{prefix}_global_candidates": count,
                f"{prefix}_supported_bins": supported.sum(),
            }
        )
        torch._assert_async(
            (count > 0) & (supported_mass > 0),
            f"no eligible {kind} candidates with supported bin probability mass",
        )

        from mimic_baseline.tasks.supermimic.data.sampling import (
            bounded_probabilities,
        )

        # Solve once in bin space, not once per replay row or minibatch.
        # upper_i / n_i = 8/N bounds each eligible row after redistribution.
        target = target / supported_mass
        upper = 8 * counts / count
        projected = bounded_probabilities(target, torch.zeros_like(q), upper)
        # A feasible target needs no redistribution. Preserve its tiny bin
        # masses exactly instead of injecting projection solver roundoff.
        mass = torch.where((target <= upper).all(), target, projected)
        target_per_candidate = mass / counts.clamp_min(1)
        local_target = target_per_candidate * local_counts
        local_mass = local_target.sum()
        torch._assert_async(
            local_mass > 0,
            f"no local eligible {kind} candidates with positive mass",
        )
        if world_size > 1:
            local_target = local_target / local_mass
            local_upper = 8 * local_counts / local_count
            local_projected = bounded_probabilities(
                local_target, torch.zeros_like(q), local_upper
            )
            proposal = torch.where(
                (local_target <= local_upper).all(), local_target, local_projected
            )
            proposal_per_candidate = proposal / local_counts.clamp_min(1)
            importance_per_bin = torch.where(
                local_counts > 0,
                world_size
                * target_per_candidate
                / proposal_per_candidate.clamp_min(torch.finfo(q.dtype).tiny),
                0.0,
            )
        else:
            # The global projection already caps the single-rank proposal.
            # Skip a redundant projection and return exactly unit weights.
            proposal_per_candidate = target_per_candidate
            importance_per_bin = torch.ones_like(q)
        weights = proposal_per_candidate[bins] * valid
        cdf = weights.cumsum(0, dtype=torch.float64)
        sampling_metrics.update(
            {
                f"{prefix}_max_candidate_probability": proposal_per_candidate.max(),
                f"{prefix}_max_target_candidate_probability": target_per_candidate.max(),
                f"{prefix}_local_mass": local_mass,
                f"{prefix}_loss_scale": world_size * local_mass,
            }
        )
        # Retain inputs so Python cannot reuse their ids while cached.
        _sampling_cache[kind] = (key, cdf, references, importance_per_bin)

    uniform = torch.rand(
        B, device=device, dtype=cdf.dtype, generator=generator
    )
    # right=True skips zero-probability plateaus, including a leading one.
    draws = torch.minimum(
        uniform * cdf[-1], torch.nextafter(cdf[-1], cdf.new_zeros(()))
    )
    return torch.searchsorted(cdf, draws, right=True), importance_per_bin


def require_mixed_support(ready, message, *, device):
    ready = torch.as_tensor(ready, device=device, dtype=torch.long).reshape(1)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    if not ready.nonzero(as_tuple=False).numel():
        raise NoMixedReplayCandidates(message)


def mixed_logical(B, kind, window, horizon, motion, probabilities, generator, *, decision_only=False, decision_weight=None, _decision_candidates, _generation, _motion_clip_end, _pmg_goal_frames, _require_mixed_support, _rows_for_ages, _sampling_cache, burn_in, camera_capacity, data, device, distributed, pmg_fraction, recurrent, sampling_metrics, size):
    if decision_only:
        candidates = _decision_candidates()
        if not candidates.numel():
            raise NoPMGDecisionSeeds(
                "no generated decision seeds; collect beyond PMG warmup"
            )
        draw = torch.randint(
            candidates.numel(), (B,), device=device, generator=generator
        )
        weight = torch.ones(B, device=device)
        # Decision counts are independent of sharded static bin layouts.
        if decision_weight is not None:
            weight = torch.as_tensor(decision_weight, device=device).expand(B)
        elif dist.is_initialized() and dist.get_world_size() > 1:
            local_count = torch.tensor(
                candidates.numel(), device=device, dtype=torch.long
            )
            global_count = local_count.clone()
            dist.all_reduce(global_count, op=dist.ReduceOp.SUM)
            weight = (
                dist.get_world_size() * local_count.double() / global_count
            ).expand(B)
        return candidates[draw], weight

    if probabilities is not None:
        if (
            probabilities.ndim != 1
            or probabilities.numel() == 0
            or probabilities.numel() != motion.num_bins
        ):
            raise ValueError("bin_probabilities must have motion.num_bins entries")
        if probabilities.device != device:
            raise RuntimeError("bin_probabilities must be on the replay device")
    refs = tuple(
        value
        for value in (
            probabilities,
            getattr(motion, "frame_bin", None),
            getattr(motion, "clip_id", None),
            getattr(motion, "clip_end", None),
        )
        if isinstance(value, torch.Tensor)
    )
    versions = tuple(
        None if value.is_inference() else value._version for value in refs
    )
    key = (
        _generation,
        window,
        horizon,
        pmg_fraction,
        _pmg_goal_frames,
        tuple(id(value) for value in refs),
        versions,
    )
    cache_name = "pmg:" + kind
    cached = _sampling_cache.get(cache_name)
    if cached is not None and cached[0] == key and None not in versions:
        cdf, importance = cached[1], cached[3]
    else:
        ages = torch.arange(size - window + 1, device=device)
        rows = _rows_for_ages(ages)
        frames = data["f"][rows].flatten()
        generated = data["ref_id"][rows].flatten() < 0
        eligible = torch.ones_like(generated)
        if recurrent:
            steps = data["ep_step"][rows]
            required = (
                burn_in
                if kind == "windows"
                else max(burn_in, camera_capacity - 1)
            )
            eligible &= (
                (steps <= ages[:, None]) | (ages[:, None] >= required)
            ).flatten()
        if kind == "starts":
            phases = data["ref_phase"][rows].flatten()
            eligible &= ~generated | (
                (phases >= 0) & (phases + horizon + _pmg_goal_frames <= 62)
            )

        bins = probabilities.numel() if probabilities is not None else 1
        groups = torch.full_like(frames, bins)
        static = ((~generated) & eligible).nonzero(as_tuple=False).flatten()
        if static.numel():
            static_frames = frames[static]
            if probabilities is not None or kind == "starts":
                ends = _motion_clip_end(motion, static_frames)
                in_clip = (
                    static_frames < ends
                    if probabilities is not None
                    else static_frames + horizon <= ends
                )
                if kind == "windows":
                    in_clip |= data["generated_source"][rows].flatten()[static]
                eligible[static] &= in_clip
            groups[static] = (
                motion.frame_bin[static_frames] if probabilities is not None else 0
            )
        local = torch.zeros(bins + 1, device=device, dtype=torch.float64)
        local.scatter_add_(0, groups, eligible.double())
        global_counts = local.clone()
        world_size = 1
        sharded_sources = (
            not distributed
            and dist.is_initialized()
            and dist.get_world_size() > 1
        )
        if distributed:
            world_size = dist.get_world_size()
            dist.all_reduce(global_counts, op=dist.ReduceOp.SUM)
        elif sharded_sources:
            world_size = dist.get_world_size()
        ns, ng = global_counts[:-1].sum(), global_counts[-1]
        ls, lg = local[:-1].sum(), local[-1]
        tiny = torch.finfo(local.dtype).tiny

        from mimic_baseline.tasks.supermimic.data.sampling import (
            bounded_probabilities,
        )

        if probabilities is None:
            supported_mass = local.new_ones(())
            target_static = global_counts[:-1] / ns.clamp_min(1)
        else:
            q = probabilities.double()
            q = q / q.sum()
            supported = global_counts[:-1] > 0
            target_static = q * supported
            supported_mass = target_static.sum()
            target_static = target_static / supported_mass.clamp_min(tiny)
            upper = torch.where(
                ns > 0, 8 * global_counts[:-1] / ns.clamp_min(1), torch.ones_like(q)
            )
            projected = bounded_probabilities(
                target_static, torch.zeros_like(q), upper
            )
            target_static = torch.where(
                (target_static <= upper).all(), target_static, projected
            )
        target_per_static = target_static / global_counts[:-1].clamp_min(1)
        local_static_mass = (target_per_static * local[:-1]).sum()
        static_rank_count = None
        if sharded_sources:
            # Static bin IDs are rank-local; only source cardinalities align.
            source_counts = torch.stack(
                (ls, lg, ((ls > 0) & (supported_mass > 0)).double())
            )
            dist.all_reduce(source_counts, op=dist.ReduceOp.SUM)
            ns, ng, static_rank_count = source_counts.unbind()
        if world_size == 1:
            proposal_per_static = target_per_static
        else:
            conditional = torch.where(
                local_static_mass > 0,
                target_per_static * local[:-1] / local_static_mass.clamp_min(tiny),
                local[:-1] / ls.clamp_min(1),
            )
            upper = torch.where(
                ls > 0,
                8 * local[:-1] / ls.clamp_min(1),
                torch.ones_like(conditional),
            )
            projected = bounded_probabilities(
                conditional, torch.zeros_like(conditional), upper
            )
            conditional = torch.where(
                (conditional <= upper).all(), conditional, projected
            )
            proposal_per_static = conditional / local[:-1].clamp_min(1)

        occupancy = ng / (ns + ng).clamp_min(1)
        target_g = (
            occupancy if kind == "windows" else local.new_tensor(pmg_fraction)
        )
        static_support = (
            static_rank_count > 0
            if sharded_sources
            else (ns > 0) & (supported_mass > 0)
        )
        target_g = torch.where(static_support, target_g, torch.ones_like(target_g))
        target_g = torch.where(ng > 0, target_g, torch.zeros_like(target_g))
        proposal_g = torch.where(ls > 0, target_g, torch.ones_like(target_g))
        proposal_g = torch.where(lg > 0, proposal_g, torch.zeros_like(proposal_g))
        proposal_s = (1 - proposal_g) * proposal_per_static
        proposal_per_group = torch.cat(
            (proposal_s, (proposal_g / lg.clamp_min(1)).reshape(1))
        )
        importance_s = torch.where(
            proposal_s > 0,
            world_size
            * (1 - target_g)
            * target_per_static
            / proposal_s.clamp_min(tiny),
            0.0,
        )
        if sharded_sources:
            importance_s = importance_s / static_rank_count.clamp_min(1)
        importance_g = torch.where(
            proposal_g > 0,
            world_size * target_g * lg / (proposal_g * ng).clamp_min(tiny),
            0.0,
        )
        importance_group = torch.cat((importance_s, importance_g.reshape(1)))
        cdf = (proposal_per_group[groups] * eligible).cumsum(0, dtype=torch.float64)
        importance = importance_group[groups]
        prefix = f"Sampling/{'wm' if kind == 'windows' else 'actor'}"
        sampling_metrics.update(
            {
                f"{prefix}_eligible_candidates": local.sum(),
                # Training._log sums this metric for sharded catalogs.
                f"{prefix}_global_candidates": local.sum()
                if sharded_sources
                else global_counts.sum(),
                f"{prefix}_unsupported_mass": 1 - supported_mass,
                f"{prefix}_pmg_fraction": proposal_g,
                f"{prefix}_pmg_occupancy": occupancy,
                f"{prefix}_pmg_candidates": lg,
                f"{prefix}_loss_scale": world_size
                * (
                    (1 - target_g) * local_static_mass
                    + target_g * lg / ng.clamp_min(1)
                ),
            }
        )
        if sharded_sources:
            sampling_metrics.update(
                {
                    f"{prefix}_pmg_target_fraction": target_g,
                    f"{prefix}_loss_scale": world_size
                    * (
                        (1 - target_g)
                        * local_static_mass
                        / static_rank_count.clamp_min(1)
                        + target_g * lg / ng.clamp_min(1)
                    ),
                }
            )
        _sampling_cache[cache_name] = (key, cdf, refs, importance)
    _require_mixed_support(
        cdf[-1] > 0, f"no eligible mixed {kind} candidates on at least one rank"
    )
    uniform = torch.rand(
        B, device=device, dtype=cdf.dtype, generator=generator
    )
    draws = torch.minimum(
        uniform * cdf[-1], torch.nextafter(cdf[-1], cdf.new_zeros(()))
    )
    logical = torch.searchsorted(cdf, draws, right=True)
    return logical, importance[logical]
