# Complete-trajectory evaluation protocols

Both protocols use the selected robot's ManagerBased environment, saved policy and validated catalog. Set CHECKPOINT, DATA and WORKSPACE to approved private paths, with a fresh output directory.

    supermimic evaluate --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-evaluation" --profile both --dry-run
    supermimic evaluate --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-evaluation" --profile both

Preflight deserializes and validates policy/configuration on CPU without starting simulation or creating the output. It does not prove native assets load. The actual run checks realized native settings.

| Setting | strict | full_clean |
|---|---|---|
| Environment | ManagerBased tracking environment | Evaluation subclass with empty termination manager |
| Tracking-failure groups | Enabled; deterministic failures | Disabled |
| Motion-end and timeout terms | Enabled; timeout beyond longest clip | Disabled |
| Domain randomization/reset/observation noise | Disabled | Disabled |
| Action delay | Saved bounds and seeded sampling | Zero in realized actuator buffers |
| Trajectory | First frame until failure or original last frame | First frame through original last frame |
| Meaning | Tracking completion, failures, return and errors | Endpoint coverage, return and errors |

Protocol version 2 measures original endpoints before training padding. Every catalog clip appears exactly once: 40 for G1, catalog-defined counts for other presets. Completed rows stop accumulating metrics at their own endpoints while remaining rows continue.

The clean profile disables termination and truncation in the native manager, rather than ignoring done flags. Runtime checks verify deterministic context, disabled noise/recovery reset roles, effective lag, finite active state/actions/rewards and continuous episode counters. A failed assertion aborts evaluation and retains failure evidence.

Each profile writes evaluation_manifest.json, runtime_profile.json, perclip.json, summary.json and its log. Records include checkpoint hash/iteration, protocol version, expected clips and effective control settings. Full-clean coverage is not tracking success: inspect errors and returns alongside strict completion.

Use [the evaluation job](evaluation-job.md) for checkpoint selection, two-profile scheduling and combined artifact validation. Revision-specific outcomes belong in [the archive](archive/README.md).
