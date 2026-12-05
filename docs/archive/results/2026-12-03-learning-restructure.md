# Learning restructuring acceptance — 2026-12-03

This is the finite learning restructuring authorized after PR #25, starting at main d2ce05c. It retains the original ManagerBased environment, one Trainer, one Replay storage owner, RobotSpec/TaskLayout, training defaults and recovery semantics. No formal training or policy/physics research was added.

## Delivered boundaries

| Batch | Change / evidence |
|---|---|
| 1 | Baseline/import/config/checkpoint ABI inventory; 299 baseline and 301 new source tests |
| 2 | Canonical networks and factory, finite old exports; initialization, parameter/state order, strict load, forward/backward and RNG across 5/29/30/37 joints and hist1/2/10; 318 tests |
| 3 | Replay storage/schema/indexing/sampling split without another owner; ring/reset/terminal/cache/weighted/mixed/recurrent parity; 332 tests |
| 4 | Original numerical operation groups relocated, consumed host fields declared, metric aggregation and atomic checkpoint I/O isolated; complete CPU learning/logging/resume parity; 335 tests |
| 5 | Execution contracts, native snapshots, preparation and provenance assigned to canonical owners; existing CLI modes extracted; adapter construction failure now closes native environment; 341 tests |
| Review | Independent whole-branch review; two network fields corrected from generic callable to actual network types, recurrent branches narrowed by transparent typing casts; 342 source tests |
| Final | Fixed-runtime source + opt-in CUDA cycle + native acceptance on e888a1f; 368 passed, 12 known actuator API deprecation warnings, 203.92s |

Commits: b3a427e (baseline), 2bad510/194e29a (networks/formatting), 655b8e7 (Replay), 649ac87 (Trainer), d0293ac (composition), 4ba9c3d (review fix), e888a1f (public CUDA parity fixture). Each independent verified change was committed and synchronized. Integration is recorded by the associated PR, merge commit and GitHub Source checks; this pre-merge report does not substitute for their status.

## Fixed runtime and numerical evidence

Python 3.12.16; Torch 2.11.0+cu128; Newton 1.6.1; Warp 1.17.0; MuJoCo-Warp 3.12.0; RTX 4090. IsaacLab source pin e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4 (installed distribution metadata reports 28.0.0). Existing runtime/environment and completed G1 experiment were preserved; allocator overrides unset.

Frozen Git baseline comparisons require exact equality (rtol=atol=0) for model initialization/order, forward/backward, Replay samples/masks/cache and full learning-cycle model/optimizer/gradient/log/checkpoint RNG. Both CPU and CUDA deterministic-transition cycles pass. The fixture uses real MotionLib/FK/MDP/Trainer/Replay with a controlled transition source; it is explicitly not native physics acceptance.

The body guard retained original numerical hashes for file moves and inverse Replay owner-field extraction. Two cold-path body changes were individually recorded; the review's three recurrent-only casts were verified by stripping casts and recovering each prior body hash. No blanket hash reset. Deferred minor: body fingerprints do not independently cover helper signature defaults/delegation bindings; sample/RNG/interface tests supply complementary evidence.

## Native integration and fixed evaluation

At d0293ac, 25 native tests passed, covering synthetic ManagerBased short training/restore/full trajectories and G1 delay, goal, recovery and control paths. Review changes afterward are static contracts and identity casts restricted to retained recurrent branches; the supported proprioceptive execution path is unchanged. Final joint regression reruns the source and native suites on e888a1f.

Private RX-P2 assembly check: existing 27-joint/28-body no-head assets, 80 controlled diagnostic steps, correct canonical action mapping and one selective reset with exactly zero unselected-state difference. It reuses the existing private diagnostic script with only a bounded step/reset schedule and separate output. This does not establish real-motion training, standing policy quality or cross-backend equivalence.

G1 full-40 strict and full_clean jobs at d0293ac used the unchanged saved model_6600, SHA256 339db1e41e541792eee56dbb7d3a906ae32a735396a10d93e43f6e7775290f7b. Both completed through the fixed evaluation job, grouped actuators/batched FK, original trajectory endpoints. Status, summary, report and all 80 per-clip records were checked; sanitized records are in the companion JSON. Strict completed 8/40 in this run; full_clean covered 40/40 with tracking_success=null. These are entry/protocol observations, not a quality improvement or equivalence claim. The previously completed formal experiment was not overwritten.

## Bounded performance observations

Same saved checkpoint, default reference execution, 2560 env, WM2048×10, policy4096, horizon32, buffer1000, warmup64. Existing profiler: 10 iterations / 5 warmup / --no-cprofile, independent outputs.

| Run | Measured 5 iterations (s) | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|
| Baseline | 7.1183 | 11.5565 | 14.1797 |
| Candidate | 6.9428 | 11.5565 | 14.1777 |
| Baseline repeat | 6.9022 | 11.5565 | 14.1797 |

All had finite parameters and zero OOM/allocation retries. Windows include final logging/checkpoint I/O; candidate/native checks used independent GPUs with limited CPU threads. These short windows do not establish stable acceleration or regression.

Native closed-loop final weights are not bitwise equal: baseline-repeat maximum absolute WM/policy/critic deltas are 0.02570/0.001515/0.03134; baseline-candidate are 0.02446/0.002134/0.03944. Candidate CUDA RNG also differs, while CPU/Python RNG agrees; baseline repeat CUDA RNG agrees. These differences are not accepted by a loosened tolerance and are not proof of equivalence. Fixed-input exact CPU/CUDA learning parity provides the isolated restructuring evidence; native contact/reset branching remains outside a bitwise closed-loop guarantee. No physical parameter or algorithm was tuned to conceal this limitation.

## Post-phase ownership cleanup

After the five planned phases, the learning tree received a bounded ownership
cleanup. Optional perception code now lives under `learning/modules/perception`,
Replay's implementation lives under `learning/storage`, algorithm operation
groups live under `learning/algorithms/operations`, and runtime helpers live
under `learning/utils`. Historical top-level imports remain thin compatibility
facades; the active implementation contains no `interfaces.py` or Mixin-based
Trainer inheritance. The same source suite and repository hygiene check were
rerun after each cleanup batch: 351 passed, 7 skipped, and hygiene passed.

## Reproduction and stopping boundary

Run the existing source suite and native suites in the pinned environment; set SUPERMIMIC_CUDA_PARITY=1 for CUDA cycle parity. Existing commands are documented in [learning ownership](../../learning-architecture.md) and [robot onboarding](../../robot-onboarding.md). Logs, checkpoints, private assets and machine configuration remain outside Git. No new dependency or environment framework was introduced.

Supported infrastructure remains separately trained robot presets, not heterogeneous batches or shared policies. RX-P2 real motions remain unavailable; recurrent/perception/PMG helper retention is not native capability acceptance. The reviewer did not judge strategy quality or cross-backend equivalence; those are explicitly outside scope. The executor checks native artifacts and final CI separately. Stop after PR/main CI and source-tree/local-remote verification.
