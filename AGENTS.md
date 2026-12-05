# Project working agreement

## Scope
- Current authorization: complete the four engineering PRs on the four-4090 server only, in order. PR1-3 are integrated; PR4 finalizes lifecycle hooks, parser/curve/reduction ownership, test layout and documentation/publication. Preserve numerical/gradient/RNG/control/checkpoint semantics. Only bounded native/6600 compatibility checks are authorized; do not restart formal training, tune policy/termination or expand datasets/backends. Final delivery: docs/engineering-acceptance.md. Historical authorizations below are evidence, not instructions to restart completed jobs.

- Active migration: adapt multiple robot presets through explicit ordered contracts in the ORIGINAL `src/supermimic/envs/manager_based.py` (the obsolete `env_managed.py` import is retired) ManagerBased path, reusing its managers and Trainer. Preserve G1 numerical behavior and default LAFAN1 workflow; additional robots use descriptions, asset factories and task presets.
- `supermimic_g1/` was the previous standalone implementation, removed from the active tree and retained in Git history at `4727620`. Reusable asset tools live in `src/supermimic/assets/`. Do not substitute it for the original ManagerBased path. Multi-backend work is deferred.
- PUBLIC repository: https://github.com/HBUTHUANGPX/sm-g1.
- Isaac Lab is pinned to v3.0.0 as a submodule. Keep project adaptations outside it.
- Historical RX-P2 code and company documents are private and outside package publication.
- On 2026-11-07 the user stopped the initial Newton run (last saved iteration 2300) and authorized G1 recovery migration: action delay, Newton self-collision, large-pose resets, four-group probabilistic termination/protection and dimension fixes. TN is explicitly excluded. The subsequent user request authorizes a NEW 3000-iteration Newton recovery run, the largest practical validated environment count, and automatic evaluation of all 40 LAFAN1 clips. Preserve the stopped flat experiment; do not resume it as recovery.

- The recovery continuation toward 20000 was stopped at the user's request (last saved checkpoint 6600). The earlier performance request authorized bounded training-performance comparisons only, preserving the 2560-environment training configuration. That historical run remains stopped. Keep benchmark checkpoints in separate directories outside the production checkpoint-selection root.

- The initial multi-robot request authorized bounded native tests, short-training comparisons and evaluation, followed by PR integration after CI. Synthetic robot checks do not establish a second physical robot's policy quality.

- On 2026-12-03 the user explicitly authorized a NEW from-scratch G1 ManagerBased Newton recovery run: 2560 environments, 6600 iterations, seed 0 and all other original training/network/control/recovery parameters retained. This overrides the earlier bounded-only restriction for this experiment, not the stopped historical run. Use an independent private persistent directory and detached job; preserve existing env.sh and reference training defaults, with no DDP. Only after successful training exit and validation of the exact final checkpoint, automatically run the fixed all-40 strict/full_clean evaluation entry. Preserve failures; never evaluate a fallback or relabel smoke weights. A newly trained 6600 checkpoint is not the historical checkpoint or a same-weight regression. TN, extra backends, perception and SOMA remain outside scope.

- On 2026-12-03 the user authorized a focused RX-P2 Newton/PhysX diagnostic comparison and velocity-limit root-cause investigation. This permits isolated diagnostic interventions, not a new multi-backend product or changes to the frozen G1 formal run. Preserve original physical inputs and report effective importer/default differences.

- On 2026-12-03 the user authorized shared Newton pre-integration velocity limiting for all supported robots, preserving inertia, PD and joint position limits. Validate collisions, selective reset and sustained dynamics against PhysX in isolated jobs. The frozen running G1 formal job and its automatic evaluation must remain untouched. Historical checkpoint restores must not silently acquire new physics.

- Final closure scope (2026-12-03, supersedes unfinished expansion suggestions): audit the existing shared architecture, run necessary final-version integration regression, and reconcile delivery documentation. The new 6600-iteration G1 run and both full-40 evaluations are complete and must remain preserved. Do not start further formal training, policy-quality analysis, termination tuning, motion rebuilding/retargeting, or further Newton/PhysX equivalence research. Missing RX-P2 real motion is a known nonblocking infrastructure limitation. Fix only evidenced defects, preserve compatibility and algorithm semantics, and stop after verified PR/CI integration and final acceptance.

- Subsequent authorization (2026-12-03): implement the bounded learning restructuring in `docs/archive/superpowers/plans/2026-12-03-learning-restructure.md`, with its linked design, after the PR #25 closure. This authorizes the six structural batches and necessary source/native short regressions, not formal training or renewed policy/physics/dataset research. Preserve the original ManagerBased path, one Trainer and Replay storage owner, RobotSpec/TaskLayout, numerical and RNG behavior, serialized configuration and checkpoint compatibility. Commit and push each independently validated change; complete PR/CI integration and the finite acceptance checklist, then stop.

## Required commit and push cycle
The user explicitly authorizes ongoing commits and pushes for this project.
1. Check Git status and preserve unrelated user work.
2. Start a short task branch from current main.
3. Implement one independently reviewable change and run relevant checks.
4. Review staged changes for credentials, private/company material, large artifacts and unintended edits.
5. Immediately commit the validated change and push the task branch. Do not accumulate validated changes until the end.
6. Repeat this cycle for each independently validated change.
7. Integrate completed work through a pull request after task-level checks pass. The approved workflow authorizes integration of completed in-scope work.
8. Report commit, branch, push result and validation evidence.

If validation or pushing fails, report it and retain local work. Verify local and remote commit IDs before claiming synchronization. Do not force-push or rewrite shared history. Do not auto-commit partially written files with a filesystem watcher.

## Reproducibility and publication
- Track code, configurations, runtime/data pins, preparation scripts and compact evaluation summaries.
- Exclude data, full logs, checkpoints, virtual environments, caches and credentials.
- Record code/runtime/data revisions, training arguments, checkpoint location/hash and evaluation scope for experiments.
- Download only LAFAN1 via the pinned script. Do not add SOMA.
- Retain licenses and attribution.
- Never publish passwords, tokens, private keys, machine-specific connection details or company infrastructure.

## Fixed evaluation workflow
- Use `supermimic eval-job --robot g1 --config <local-config>` for the supported G1 delayed-PD recovery checkpoints; `--checkpoint` selects a specific saved model, otherwise the configured root supplies the latest numeric checkpoint.
- Actuators use grouped execution in training and evaluation; the reference actuator execution path is removed. Both strict and full_clean retain all 40 clips at original lengths. Per-joint delay, reset and RNG semantics remain unchanged; reference FK remains available independently.
- Reuse the deployed, verified entry point and existing private local configuration. Do not invent per-request rollout/PowerShell/report scripts or manually assemble result tables when the fixed entry point suffices.
- Require job `status.json` complete and validated `summary.json` / `report.md`; display those results. Full-clean coverage is not tracking success. Log failure artifacts honestly.
- Machine paths, connections, data, checkpoints and full logs stay outside publication. Local `*.local.json` configuration must never be committed.

## Training performance workflow
- Original training configuration and Trainer remain authoritative. Execution-only switches are `--training-execution grouped` with `--kinematics-execution lean`; use `bounded --fk-chunk-size 16384` when trading recomputation for lower FK memory. Actuator execution is always grouped; legacy grouped switches are accepted and explicit reference actuator switches are rejected. FK/recompute execution modes and defaults are unchanged. Independent-joint actuator comparisons belong only in validation, not production execution.
- Use `supermimic profile --robot g1` for bounded comparisons with the same checkpoint and original shapes. Use 10 iterations, 5 warmup iterations and `--no-cprofile` for throughput comparisons; this window includes final normal logging/checkpoint I/O.
- Do not promote isolated FK speedups or one short training trial into a stable whole-training improvement. Record allocator settings, allocated versus reserved memory, runtime versions and numerical checks. See `docs/archive/results/2026-11-09-g1-training-runtime.md`.
