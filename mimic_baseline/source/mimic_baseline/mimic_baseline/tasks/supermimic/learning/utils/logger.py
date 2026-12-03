"""Training metrics aggregation and lightweight logging sinks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def reduce_pending(pending, pending_counts):
    local_sums = {
        name: torch.stack(values).sum() for name, values in pending.items()
    }
    local_counts = {
        name: (
            torch.stack(pending_counts[name]).sum()
            if name in pending_counts
            else torch.tensor(
                len(values),
                dtype=torch.float32,
                device=local_sums[name].device,
            )
        )
        for name, values in pending.items()
    }
    return local_sums, local_counts


def scalar_metrics(metric_names, metric_sums, metric_counts, summed_diagnostics):
    values = (
        torch.stack(
            tuple(
                value
                if name in summed_diagnostics
                else value / count.clamp_min(1.0)
                for name, value, count in zip(
                    metric_names, metric_sums, metric_counts, strict=True
                )
            )
        )
        .detach()
        .cpu()
        .tolist()
    )
    return dict(zip(metric_names, values, strict=True))


def format_metrics(metrics):
    return " | ".join(
        f"{key} {value:.4g}"
        for key, value in metrics.items()
        if key.startswith(("Train/", "Model/loss", "Loss/", "Training/", "Counts/"))
    )


class JsonlLogger:
    """Small local logger; SwanLab can be attached without changing Trainer."""

    def __init__(self, path: str | Path, swanlab: Any | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.swanlab = swanlab

    def log(self, metrics: dict[str, float], step: int) -> None:
        row = {"iteration": step, **metrics}
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
        if self.swanlab is not None:
            self.swanlab.log(metrics, step=step)

    def close(self) -> None:
        if self.swanlab is not None and hasattr(self.swanlab, "finish"):
            self.swanlab.finish()
            self.swanlab = None


__all__ = ["JsonlLogger", "reduce_pending", "scalar_metrics", "format_metrics"]
