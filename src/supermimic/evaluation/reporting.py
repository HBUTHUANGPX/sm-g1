"""Original evaluation reporting functions."""

from __future__ import annotations

import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from supermimic.evaluation.metrics import validate_results
from supermimic.evaluation.profiles import PROFILES, PROTOCOL_VERSION


def motion_category(name: str) -> str:
    """Derive a stable evaluation category from a motion path/name."""
    normalized = str(name).replace("\\", "/")
    parts = [part for part in normalized.split("/") if part]
    if len(parts) > 1:
        return parts[-2].lower()
    leaf = Path(parts[-1] if parts else "").stem
    token = re.split(r"[_.\-]", leaf, maxsplit=1)
    return token[0].lower() or "uncategorized"


def _write_per_clip_csv(path: Path, records: list[dict[str, Any]]) -> None:
    columns = [
        "suite",
        "name",
        "category",
        "clip_id",
        "clip_start",
        "clip_end",
        "full_clip_frames",
        "steps",
        "return",
        "normalized_return",
        "terminated",
        "completed",
        "outcome",
        "termination_policy",
        "push_speed",
        "root_xy_rmse",
        "root_z_rmse",
        "root_rotation_rmse_rad",
        "joint_rmse",
        "body_position_rmse",
        "body_orientation_rmse_rad",
        "diagnostic_final_dwell_ok",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key) for key in columns})


def _write_category_csv(path: Path, grouped: dict[str, dict[str, Any]]) -> None:
    columns = [
        "suite",
        "category",
        "clips",
        "mean_normalized_return",
        "completion_rate",
        "termination_rate",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for key in sorted(grouped):
            writer.writerow({column: grouped[key][column] for column in columns})


def write_results(
    output_dir: str | os.PathLike[str],
    records: list[dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Write per-clip JSON/CSV and category aggregates with explicit suite labels."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    grouped_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped_records[record["category"]].append(record)
    grouped: dict[str, dict[str, Any]] = {}
    for category, rows in grouped_records.items():
        count = len(rows)
        grouped[category] = {
            "suite": rows[0]["suite"],
            "category": category,
            "clips": count,
            "mean_normalized_return": sum(float(row["normalized_return"]) for row in rows) / count,
            "completion_rate": sum(bool(row["completed"]) for row in rows) / count,
            "termination_rate": sum(bool(row["terminated"]) for row in rows) / count,
            "outcomes": {
                outcome: sum(row["outcome"] == outcome for row in rows)
                for outcome in sorted({row["outcome"] for row in rows})
            },
        }
    payload = {
        "metadata": metadata or {},
        "by_category": grouped,
        "clips": records,
    }
    (output / "perclip.json").write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    _write_per_clip_csv(output / "perclip.csv", records)
    _write_category_csv(output / "by_category.csv", grouped)
    return grouped


def write_clean_results(output_dir, records, metadata=None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = [{k: v for k, v in row.items() if k != "completed"} for row in records]
    categories = defaultdict(list)
    for row in rows:
        categories[row["category"]].append(row)
    grouped = {
        category: {
            "category": category,
            "clips": len(items),
            "coverage_rate": sum(bool(r["covered_to_end"]) for r in items) / len(items),
            "tracking_success": None,
            "mean_normalized_return": sum(r["normalized_return"] for r in items) / len(items),
        }
        for category, items in categories.items()
    }
    (output / "perclip.json").write_text(
        json.dumps(
            {
                "metadata": metadata or {},
                "clips": rows,
                "by_category": grouped,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for name, values in [("perclip", rows), ("by_category", list(grouped.values()))]:
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]) if values else [])
            writer.writeheader()
            writer.writerows(values)
    return grouped


def validate_runtime(checks, profile, *, recovery_enabled=False):
    """Require observed before/after rollout evidence; never infer it from flags."""
    for sample in (checks, checks.get("after_rollout", {})):
        if sample.get("profile") != profile or sample.get("protocol_version") != PROTOCOL_VERSION:
            raise ValueError("Missing or incompatible runtime profile evidence")
        for key in (
            "domain_randomization",
            "reset_noise",
            "recovery_reset_roles",
            "full_trajectory_is_tracking_success",
        ):
            if sample.get(key) is not False:
                raise ValueError(f"Invalid runtime evidence: {key}")
        corruption = sample.get("observation_corruption")
        if not isinstance(corruption, dict) or not corruption or any(v is not False for v in corruption.values()):
            raise ValueError("Missing or enabled observation corruption evidence")
        terms = sample.get("active_termination_terms")
        delays = sample.get("action_delay_ticks")
        if not isinstance(terms, list) or not isinstance(delays, dict):
            raise ValueError("Missing termination or delay evidence")  # noqa: TRY004
        if profile == "full_clean":
            if terms or not delays or any(not lags or any(lag != 0 for lag in lags) for lags in delays.values()):
                raise ValueError("Full-clean runtime has termination or nonzero/missing delay")
        else:
            required = {"height", "tilt", "motion_end", "time_out"}
            if recovery_enabled:
                required |= {"ankle", "wrist"}
            if not required.issubset(terms):
                raise ValueError("Strict runtime is missing native termination terms")


def build_report(results, payloads, identity):

    expected_profiles = PROFILES if identity.get("profile") == "both" else None
    if expected_profiles is not None and set(results) != set(expected_profiles):
        raise ValueError("Both-profile report requires strict and full_clean results")
    requested_kinematics = identity.get("kinematics_execution", "reference")
    if requested_kinematics not in ("reference", "batched"):
        raise ValueError("Unknown requested kinematics execution")
    profiles = {}
    for profile, summary in results.items():
        if (
            profile not in PROFILES
            or summary.get("profile") != profile
            or summary.get("protocol_version") != PROTOCOL_VERSION
        ):
            raise ValueError("Invalid report protocol")
        if summary.get("checkpoint_sha256") != identity["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash changed during evaluation")
        if identity.get("input_manifest") is not None and summary.get("input_manifest") != identity["input_manifest"]:
            raise ValueError("Evaluation input identity differs across profiles")
        payload = payloads[profile]
        if summary.get("kinematics_execution", "reference") != requested_kinematics:
            raise ValueError("Summary kinematics differs from requested execution")
        runtime = payload.get("runtime_checks", {})
        for sample in (runtime, runtime.get("after_rollout", {})):
            if sample.get("kinematics_execution", "reference") != requested_kinematics:
                raise ValueError("Observed kinematics differs from requested execution")
        metrics = validate_results(
            payload,
            summary["expected_clips"],
            profile=profile,
            expected_steps=summary["expected_steps"],
        )
        validate_runtime(
            payload.get("runtime_checks", {}),
            profile,
            recovery_enabled=summary.get("recovery_enabled", False),
        )
        profiles[profile] = {
            **summary,
            **metrics,
            "runtime_evidence_validated": True,
            "clips_detail": payload["clips"],
        }
    if len({tuple(sorted(p["expected_clips"])) for p in profiles.values()}) != 1:
        raise ValueError("Profile clip sets differ")
    combined = {
        **identity,
        "protocol_version": PROTOCOL_VERSION,
        "full_trajectory_is_tracking_success": False,
        "profiles": profiles,
    }
    lines = [
        f"# {identity.get('robot', 'G1')} evaluation",
        "",
        f"Checkpoint SHA256: `{identity['checkpoint_sha256']}`",
        f"Source revision: `{identity['source']['source_revision']}`",
        f"Execution: `{identity['execution']}`",
        f"Kinematics execution: `{requested_kinematics}`",
        f"Scheduling: `{identity.get('scheduling', 'sequential')}`",
        f"Evaluation wall seconds: {identity.get('evaluation_wall_seconds', 'unrecorded')}",
        "",
        "Full-clean coverage is not tracking success. Strict completion uses native tracking termination.",
        "",
    ]
    for profile, summary in profiles.items():
        rate = (
            f"{summary['completed']}/{summary['clips']} completed"
            if profile == "strict"
            else f"{summary['covered_clips']}/{summary['clips']} covered; tracking success not measured"
        )
        lines += [
            f"## {profile}",
            "",
            f"Profile elapsed seconds: {summary.get('elapsed_seconds', 'unrecorded')}; log: `evaluation/{profile}/evaluation.log`",
            "",
            f"{rate}; mean normalized return: {summary['mean_normalized_return']:.6f}.",
            "",
            "| Clip | Steps | Covered to end | Strict completed | Normalized return | Root XY RMSE | Joint RMSE |",
            "|---|---:|:---:|:---:|---:|---:|---:|",
        ]
        for row in sorted(summary["clips_detail"], key=lambda r: r["name"]):

            def metric(key, row=row):
                value = row.get(key)
                return "—" if value is None else f"{value:.6f}"

            completed = str(row.get("completed", False)) if profile == "strict" else "not measured"
            lines.append(
                f"| {row['name']} | {row['steps']} | {row.get('covered_to_end')} | {completed} | {metric('normalized_return')} | {metric('root_xy_rmse')} | {metric('joint_rmse')} |"
            )
        lines.append("")
    return combined, "\n".join(lines)


def write_report(output, results, identity):
    output = Path(output)
    payloads = {}
    for profile in results:
        directory = output / "evaluation" / profile
        payload = json.loads((directory / "perclip.json").read_text())
        runtime = json.loads((directory / "runtime_profile.json").read_text())
        if payload.get("metadata", {}).get("evaluation") != runtime:
            raise ValueError("Per-clip runtime evidence differs from runtime_profile.json")
        for sample in (runtime, runtime.get("after_rollout", {})):
            if sample.get("execution") != identity["execution"]:
                raise ValueError("Observed execution differs from requested execution")
        payloads[profile] = {**payload, "runtime_checks": runtime}
    combined, markdown = build_report(results, payloads, identity)
    (output / "summary.json").write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8")
    (output / "report.md").write_text(markdown, encoding="utf-8")
    return combined
