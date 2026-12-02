# Multi-robot ManagerBased acceptance — 2026-12-02

The existing ManagerBased/Managers/Trainer implementation now consumes ordered robot and task contracts. This is an execution and compatibility acceptance report, not a policy-quality result.

## Source and inputs

- Baseline: `88b6b3c692d247d2726f0cd8f9527a99b465564e`.
- Validated executable candidate: `d4ec033d2ec656b22c9d284b13fa7afa7603d3c8`. Both evaluation checkouts stayed clean and fixed throughout their runs; later report-only commits do not change executable source.
- Input: iteration-2 smoke checkpoint, SHA256 `b624db0253a59e8b82ea18da6c380e71e1c187c0082d67b3b04a8bad8dd16c9e`. It is not the historical iteration-6600 trained policy.
- Forty LAFAN1 clips; declared dataset pin `ce1572906efe6157840e8474d5a0d7aa87481e74`. Migrated source CSV hashes matched the read-only source; remote blob identity was not independently reverified.
- Python 3.12.16, Torch 2.11.0+cu128, Newton 1.6.1, Warp 1.17.0, MuJoCo 3.12.0; IsaacLab v3.0.0 at `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`.
- One visible RTX 4090 (driver 570.153.02; reported memory 46068 MiB), OMP/MKL threads 8, native PyTorch allocator with no allocator override. Data, environments, checkpoints and complete logs remain private.

## Regression and native verification

- CPU/real-URDF suite: **240 passed**; final CUDA/real-URDF suite: **240 passed**. Native actuator delay: **4 passed**. Native state-relative checkpoint evaluation: **1 passed**.
- A fresh whole-branch review found five important gaps. Each was reproduced before correction: >29-joint tail loss/diagnostics, injected MDP coordinate mismatch, state-relative goal forwarding, unbounded continuous-joint limits, and contradictory converted-cache metadata. The original hashes remain recorded; the newly parameterized WM rollout was moved into the explicit exception inventory.
- Newton recovery: 64 environments, 205 finite steps; delay ticks 0–4, large-pose resets, clearance, protection boundary, deterministic evaluation, partial reset and self-contact checks passed.
- Same real URDF, motion and checkpoint on CPU: observations, noise, goals, states, next states, critic features, reward, WM target, seven input/action gradients and RNG — **16/16 bitwise equal, maximum absolute difference 0**.
- All four bounded audits resumed the original networks from iteration 2 to 12. Saved tensors were finite, parameter names unchanged, and optimizer counters advanced WM +100, policy +10, critic +200. Candidate checkpoints also saved the ordered robot contract.
- Publication hygiene and an allowlist export passed. All 160 exported file hashes matched, and the exported package passed verified-release identity/import checks.

## Matched bounded training

Each audit used 2560 environments, WM batch 2048 × 10, policy batch 4096, horizon 32, buffer 1000 and warmup 64. Ten iterations included five warmup iterations and five measured iterations, with cProfile disabled and synchronized training-health checks enabled. All histories, losses and gradient norms passed; allocation retries and OOM events were zero.

| Source | Actuators / FK | Measured five iterations (s) | Whole-audit allocated peak (GiB) | Whole-audit reserved peak (GiB) |
|---|---|---:|---:|---:|
| baseline | reference / reference | 7.9687 | 11.5561 | 14.1777 |
| candidate | reference / reference | 8.4004 | 11.5561 | 14.1777 |
| baseline | grouped / bounded, chunk 16384 | 8.0189 | 11.1744 | 13.7168 |
| candidate | grouped / bounded, chunk 16384 | 8.0744 | 11.1744 | 13.7168 |

These are single short audit windows with health-check synchronization and normal final logging/checkpoint I/O. They do not establish stable throughput, a speedup or a regression. Allocated and reserved peaks include refill and warmup; matched implementations have the same observed memory peaks.

## Fixed-entrypoint all-40 evaluation

All three jobs used `scripts/run_g1_evaluation.py`, both strict/full_clean profiles, grouped actuators and batched FK. Each has `status.json: complete`, validated `summary.json` and `report.md`. Every original clip endpoint was checked.

| Source | Strict completed | Strict mean normalized return | Full-clean coverage | Full-clean mean normalized return | Job wall time (s) |
|---|---:|---:|---:|---:|---:|
| baseline | 0/40 (4 steps) | 0.000208802400558 | 40/40 | 0.220022454359 | 155.03 |
| candidate | 0/40 (4 steps) | 0.00020880239945 | 40/40 | 0.220022417261 | 154.85 |
| baseline-repeat | 0/40 (4 steps) | 0.000208802397512 | 40/40 | 0.220022444713 | 153.97 |

Full-clean coverage is not tracking success. It disables failure termination and does not assign a tracking-completion result. The iteration-2 checkpoint is only a smoke-test input.

### Raw per-clip comparison

All row fields were compared, rather than rounded report values: 960 scalar fields in strict and 920 in full_clean. Clip names, endpoints, termination/coverage outcomes and all other non-metric fields matched. Floating metrics were **not bitwise equal**.

| Profile / metric | Candidate versus baseline maximum absolute difference | Unchanged-baseline repeat maximum absolute difference |
|---|---:|---:|
| strict / normalized_return | 3.63664703e-11 | 2.64134737e-11 |
| strict / root_xy_rmse | 4.02092121e-09 | 2.55973324e-09 |
| strict / root_rotation_rmse_rad | 1.25692499e-06 | 2.26002929e-07 |
| strict / joint_rmse | 2.18054512e-08 | 1.99210461e-08 |
| strict / body_position_rmse | 3.03805064e-08 | 2.36988612e-08 |
| full_clean / normalized_return | 7.94181138e-07 | 7.4380342e-07 |
| full_clean / root_xy_rmse | 0.000390429893 | 0.000385129329 |
| full_clean / root_rotation_rmse_rad | 0.000997466334 | 0.000999054513 |
| full_clean / joint_rmse | 8.45926887e-06 | 8.62845601e-06 |
| full_clean / body_position_rmse | 3.01893004e-06 | 3.04795816e-06 |

The unchanged-source repeat also varies. This establishes that this simulator execution is not bitwise repeatable; it does not prove that every candidate/baseline difference has the same cause or establish statistical equivalence. The machine-readable companion retains all metric maxima and changed-value counts.

## Limits and decisions

- No formal training resumed. No convergence, stable speedup, or second physical-robot training-quality claim is made.
- Native passive-joint control remains unsupported; non-policy state joints require explicit fixed-servo targets. Unsupported topology and inconsistent ordered schemas fail explicitly.
- One review minor is deferred: explicit-motion `--mode prepare` can report a converted-clip count before validating the supplied paths. Actual execution still validates inputs; prepare is not an input-validity certificate.
- The verified cu128 environment was copied and its interpreter/entrypoint/editable references repaired before CUDA/native tests. This avoids assuming that a copied environment relocates automatically; stale-path risk was checked.
- The cache correction also covers a baseline-existing weakness because cache/schema validation is part of this refactor. The risk of changing interpreted data was covered by corruption regressions and G1 numerical/evaluation comparisons.
- An extra unchanged-baseline evaluation was run to assess repeatability after raw metric differences appeared. It costs one bounded evaluation and supports no training-quality inference.
- PR integration is gated on the repository Source checks workflow. The forge records the final CI and merge outcome.

[Machine-readable acceptance](2026-12-02-multi-robot.json).
