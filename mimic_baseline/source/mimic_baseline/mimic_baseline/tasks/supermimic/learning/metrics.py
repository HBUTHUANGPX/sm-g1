"""Pure aggregation of already-computed values; never samples replay or RNG."""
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
                    metric_names,
                    metric_sums,
                    metric_counts,
                    strict=True,
                )
            )
        )
        .detach()
        .cpu()
        .tolist()
    )
    metrics = dict(zip(metric_names, values, strict=True))
    return metrics


def format_metrics(metrics):
    printable = " | ".join(
        f"{key} {value:.4g}"
        for key, value in metrics.items()
        if key.startswith(
            ("Train/", "Model/loss", "Loss/", "Training/", "Counts/")
        )
    )
    return printable
