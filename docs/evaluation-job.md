# Reusable evaluation jobs

Use the pinned runtime and installed package. Evaluation requires clean committed source or an exported release with matching manifest hashes. Modified release files fail validation. Keep configuration, input data, weights and full output outside the repository.

A private JSON job configuration selects resources and output ownership:

```json
{
  "robot": "g1",
  "data_root": "/your/private/data",
  "checkpoint_root": "/your/private/run",
  "output_root": "/your/private/evaluation-jobs"
}
```

Relative paths resolve against the config file directory. JSON does not expand shell variables. The active Python interpreter launches child jobs.

    supermimic eval-job --robot g1 --config "$WORKSPACE/evaluation.local.json"
    supermimic eval-job --robot g1 --config "$WORKSPACE/evaluation.local.json" --checkpoint "$CHECKPOINT"

Without --checkpoint, selection chooses the highest numeric model_N.pt directly in checkpoint_root or its train subdirectory; ties fail. Other robot presets can provide explicit motion_file, robot_urdf and robot_usd paths, using the same job lifecycle and rollout.

## Execution and output

The job defaults to strict and full_clean, grouped actuators, batched evaluation FK and parallel scheduling. Each process evaluates the complete catalog, with 40 clips for G1. --scheduling sequential avoids overlapping profiles. --profile strict or --profile full_clean selects one protocol. On failure the parent waits for already-running children, retains logs and reports failure rather than partial success.

Actuators execute in groups with independent per-joint delays and RNG ordering. --execution grouped is accepted; reference actuator execution is rejected. --kinematics-execution reference selects per-link FK. Batched FK is supported for evaluation and explicit profiling, not standard training.

Each invocation creates a unique directory. status.json records running/failed/complete, elapsed time and source/checkpoint identity. Profile subdirectories retain execution logs, manifests, runtime checks, per-clip results and summaries. Successful validation produces combined summary.json and report.md with every requested clip/protocol row. Input identity is checked again after evaluation. Missing, mutated or incomplete artifacts cannot produce success.

progress.json reports vector steps, active clips, elapsed time and estimated remaining time every 256 steps. Profile elapsed times overlap under parallel scheduling and must not be summed as job wall time. Endpoint coverage in full_clean is not tracking success; see [protocol definitions](evaluation-profiles.md).

## Queue after a run

Use a separate clean evaluation release; preserve the running training source and job configuration.

    supermimic eval-after-run --robot g1 --wait-run "$RUN" --expected-training-revision "$TRAINING_SHA" --source-revision "$EVALUATION_SHA" --target-iteration "$TARGET_ITERATION" --data-root "$DATA" --output "$WORKSPACE/new-queue"

The queue reads the existing run and waits through training/evaluating until complete. It validates source pins, target checkpoint iteration/hash and policy preflight before launching both protocols. An upstream failure, revision mismatch or timeout fails the queue. Release files are checked before waiting and launch. The queue's status records waiting/evaluating/complete/failed.

## Bounded diagnostics

    supermimic profile --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-profile" --iterations 10 --warmup-iterations 5 --no-cprofile
    supermimic profile --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-eval-profile" --target evaluation --steps 1024 --actuators grouped --kinematics batched

Profiling uses the same runner or rollout and writes profile.json. Bounded evaluation never publishes full-evaluation success. --verify-state-cache adds observation/read checks and synchronization, so keep it separate from timing comparisons. Native rollout variation alone is not policy improvement or a stable performance result. Runtime and evidence requirements are in [supported scope](supported-scope.md) and [the archive](archive/README.md).
