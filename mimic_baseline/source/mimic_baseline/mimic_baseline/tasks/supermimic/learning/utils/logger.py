"""Training metrics aggregation and lightweight logging sinks."""

from __future__ import annotations

import json
import time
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


class TrainingLogger:
    """Accumulate per-rank tensors until the runner reaches a logging boundary."""

    def __init__(self, sink, profiler, distributed, device, cuda_cache):
        self.sink = sink
        self.profiler = profiler
        self.distributed = distributed
        self.device = device
        self.cuda_cache = cuda_cache
        self._pending = {}
        self._pending_counts = {}
        self.start_interval(0)

    def clear(self):
        self._pending.clear()
        self._pending_counts.clear()

    def start_interval(self, iteration: int):
        self._last_log_iteration = iteration
        self._last_log_time = time.monotonic()

    def accumulate(
        self,
        metrics: dict[str, torch.Tensor],
        *,
        sample_counts: dict[str, int] | None = None,
    ) -> None:
        for name, value in metrics.items():
            count = None if sample_counts is None else sample_counts.get(name)
            if count is not None:
                value = value.detach().float().sum()
                self._pending_counts.setdefault(name, []).append(
                    torch.tensor(
                        count,
                        dtype=torch.float32,
                        device=value.device,
                    )
                )
            elif value.numel() != 1:
                value = value.detach().float().mean()
            self._pending.setdefault(name, []).append(value.detach())

    def log(self, iteration: int, *, diagnostics_fn, sampler, replay, num_bins,
            training_metrics, wm_batches: int, final: bool = False) -> None:
        if not self._pending and not final:
            return
        local_sums, local_counts = reduce_pending(self._pending, self._pending_counts)
        self._pending.clear()
        self._pending_counts.clear()
        diagnostics = diagnostics_fn()
        if sampler is not None:
            diagnostics.update(sampler.metrics())
            diagnostics.update(replay.sampling_metrics)
        sharded = bool(getattr(sampler, "sharded", False))
        summed_diagnostics = set()
        if sharded:
            summed_diagnostics = {
                "Sampling/visits",
                "Sampling/failures",
                "Sampling/visited_bins",
            }
            summed_diagnostics.update(
                name
                for name in diagnostics
                if name.startswith("Sampling/")
                and name.endswith(("_global_candidates", "_supported_bins"))
            )
            diagnostics["Sampling/mastery_mean"] = (
                diagnostics["Sampling/mastery_mean"] * num_bins
            )
            if self.distributed is not None and self.distributed.enabled:
                # One log-boundary collective obtains both extrema; max(x) = -min(-x).
                extrema = torch.stack(
                    (
                        diagnostics["Sampling/mastery_min"],
                        -diagnostics["Sampling/mastery_max"],
                    )
                )
                torch.distributed.all_reduce(extrema, op=torch.distributed.ReduceOp.MIN)
                diagnostics["Sampling/mastery_min"] = extrema[0]
                diagnostics["Sampling/mastery_max"] = -extrema[1]
        diagnostic_count = torch.tensor(
            1.0,
            dtype=torch.float32,
            device=self.device,
        )
        if self.distributed is not None:
            gathered_names = self.distributed.all_gather_objects(tuple(local_sums))
            metric_names = sorted({name for names in gathered_names for name in names})
            metric_sums = [
                local_sums.get(
                    name,
                    torch.zeros((), dtype=torch.float32, device=self.device),
                )
                for name in metric_names
            ]
            metric_counts = [
                local_counts.get(
                    name,
                    torch.zeros((), dtype=torch.float32, device=self.device),
                )
                for name in metric_names
            ]
        else:
            metric_names = list(local_sums)
            metric_sums = list(local_sums.values())
            metric_counts = list(local_counts.values())
        metric_names.extend(diagnostics)
        metric_sums.extend(diagnostics.values())
        metric_counts.extend(
            diagnostic_count * num_bins
            if sharded and name == "Sampling/mastery_mean"
            else diagnostic_count
            for name in diagnostics
        )
        if metric_sums:
            if self.distributed is not None:
                metric_sums, metric_counts = self.distributed.sum_and_count_tensors(
                    metric_sums,
                    metric_counts,
                )
            metrics = scalar_metrics(metric_names, metric_sums, metric_counts, summed_diagnostics)
        else:
            metrics = {}
        metrics.update(training_metrics)
        metrics.update(self.profiler.drain())
        # The model timer measures one minibatch; report total time per update.
        for name in (
            "collection",
            "actor",
            "critic",
            "model",
            "pmg_prior",
            "pmg_execution",
            "pmg_prepare_per_control_step",
        ):
            key = f"Performance/{name}"
            if key in metrics:
                batches = wm_batches if name == "model" else 1
                metrics[f"Performance/{name}_s"] = metrics.pop(key) * batches / 1000
        now = time.monotonic()
        metrics["Performance/iterations_per_second"] = (
            iteration - self._last_log_iteration
        ) / max(now - self._last_log_time, 1e-9)
        self._last_log_time = now
        self._last_log_iteration = iteration
        if self.device.type == "cuda":
            metrics.update(self.cuda_cache.metrics())
            metrics["Memory/allocated_gib"] = (
                torch.cuda.memory_allocated(self.device) / 2**30
            )
            metrics["Memory/reserved_gib"] = (
                torch.cuda.memory_reserved(self.device) / 2**30
            )
            metrics["Memory/max_allocated_gib"] = (
                torch.cuda.max_memory_allocated(self.device) / 2**30
            )
        is_main = self.distributed is None or self.distributed.is_main
        if self.sink is not None and is_main:
            self.sink.log(metrics, iteration)
        if is_main:
            printable = format_metrics(metrics)
            print(f"iteration {iteration} | {printable}", flush=True)


__all__ = ["JsonlLogger", "TrainingLogger", "reduce_pending", "scalar_metrics", "format_metrics"]
