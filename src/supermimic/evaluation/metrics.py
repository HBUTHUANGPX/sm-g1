"""Original evaluation metrics functions."""

from __future__ import annotations

import math

import torch

from supermimic.data.reference import ReferenceBatch
from supermimic.evaluation.profiles import PROFILES
from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG
from supermimic.tasks.tracking.mdp import unflatten_state


def _max_step_reward() -> float:
    return DEFAULT_MDP_CFG.reward.max_step_reward(DEFAULT_MDP_CFG.timing)


def normalized_clip_return(
    total_return: float,
    clip_start: int,
    clip_end: int,
    *,
    duration_steps: int | None = None,
    max_step_reward: float = _max_step_reward(),
) -> float:
    """Normalize by the reward ceiling over the reported simulation duration."""
    steps = max(int(clip_end) - int(clip_start), 1) if duration_steps is None else max(int(duration_steps), 1)
    return float(total_return) / (steps * max_step_reward)


def _step_metrics(
    executed: dict[str, torch.Tensor],
    reference: ReferenceBatch,
    terms: dict[str, torch.Tensor],
    *,
    layout,
) -> dict[str, torch.Tensor]:
    """Compute per-environment squared errors on the simulator device."""
    actual = unflatten_state(executed["s1"], layout=layout)
    root_error = actual[0] - reference.now.p
    relative_rotation = actual[1].transpose(-1, -2) @ reference.now.R
    cosine = ((relative_rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return {
        "root_xy_rmse": root_error[..., :2].square().sum(-1),
        "root_z_rmse": root_error[..., 2].square(),
        "root_rotation_rmse_rad": torch.acos(cosine).square(),
        "joint_rmse": (actual[4] - reference.now.q).square().mean(-1),
        "body_position_rmse": terms["e_body_pos"],
        "body_orientation_rmse_rad": terms["e_body_ori"],
    }


def mean_metric(rows, key, *, cast=None):
    """Reduce in input order, retaining each report's numeric/boolean interpretation."""
    values = (row[key] for row in rows)
    return sum(values if cast is None else (cast(value) for value in values)) / len(rows)


def validate_results(payload, expected_names, *, profile="strict", expected_steps=None):
    if profile not in PROFILES:
        raise ValueError(f"Unknown evaluation profile: {profile}")
    rows = payload["clips"]
    if (
        not expected_names
        or len(set(expected_names)) != len(expected_names)
        or len(rows) != len(expected_names)
        or {r["name"] for r in rows} != set(expected_names)
    ):
        raise ValueError("Evaluation must contain exactly every source clip once")
    for row in rows:
        if any(isinstance(v, (int, float)) and not math.isfinite(v) for v in row.values()):
            raise ValueError(f"Nonfinite evaluation metrics: {row['name']}")
    if profile == "full_clean":
        if expected_steps is None or set(expected_steps) != set(expected_names):
            raise ValueError("Clean evaluation requires original source trajectory lengths")
        for row in rows:
            expected = expected_steps[row["name"]]
            if (
                row.get("steps") != expected
                or row.get("full_clip_frames") != expected + 1
                or row.get("terminated") is not False
                or row.get("covered_to_end") is not True
                or "tracking_success" not in row
                or row["tracking_success"] is not None
            ):
                raise ValueError(f"Invalid full-clean trajectory coverage: {row['name']}")
        return {
            "clips": len(rows),
            "covered_clips": len(rows),
            "coverage_rate": 1.0,
            "tracking_success": None,
            "full_trajectory_is_tracking_success": False,
            "mean_normalized_return": mean_metric(rows, "normalized_return"),
        }
    return {
        "clips": len(rows),
        "completed": sum(bool(r["completed"]) for r in rows),
        "completion_rate": mean_metric(rows, "completed", cast=bool),
        "mean_normalized_return": mean_metric(rows, "normalized_return"),
        "failed_clips": [r["name"] for r in rows if not r["completed"]],
    }
