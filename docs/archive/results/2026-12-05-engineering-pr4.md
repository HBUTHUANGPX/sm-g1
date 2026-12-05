# Engineering PR4: final organization and lifecycle observation

Validated runtime tree: `da236f2dd1f56e8a585448cf68b06c2845454b90`; reviewed packaging candidate: `2480c31c99dee93ee0eea3074b795df15634468a`; base PR3 merge: `e3186f859f032389e84373981a33618a36268149`. All implementation, Git operations and acceptance ran on the four-4090 server with the fixed private runtime. Full logs, checkpoints, datasets and private robot resources remain outside Git.

The review fix changes package resources/metadata and regression gates only. All 126 production Python files are byte-identical to the native/real6600 validated runtime tree. The source/CUDA and isolated-wheel gates were rerun for the fix; native and real6600 evidence below is explicitly from the unchanged runtime tree. Later report-only commits do not change those execution inputs.

## Changes

ModelBasedRunner provides explicit refill/iteration/collection/metrics/train-end events. Algorithm diagnostics observe the existing gradient norm and imagined history points. Profiling no longer replaces collect/set_lr/update methods or raises BenchmarkComplete to interrupt a run. Original finite gradient clipping remains. Observer-on/off learning-cycle tests compare snapshots, metrics, gradients and RNG exactly.

Evaluation profiling bounds the same rollout and can verify actual cached/native state reads. Bounded runs do not write complete-evaluation success reports. MotionParser owns catalog/metadata parsing, TorqueSpeedCurve owns the original validation/anchor/PCHIP calculations, and metrics owns ordered report reductions; operation order and protocol fields are preserved.

Tests are organized into unit, robots/g1/rxp2/synthetic and gpu; no G1 assertion was removed. Historical plans/results are archived, current guides use the installed package/CLI, and committed package discovery/resources plus Git objects replace the manually duplicated publication inventory. Hygiene still rejects sensitive/generated/large/nonregular files.

## Clean-tree acceptance

| Gate | Result |
|---|---|
| Source and fixed-seed CUDA numerical/gradient/RNG regression after review fix | 477 passed, 82.69 s |
| Native G1/synthetic/solver integration on the identical runtime tree | 24 passed, zero skipped, 137.90 s |
| Isolated staged wheel, hygiene, Ruff and CPU suite after review fix | 472 passed, 5 expected CUDA skips, 80.36 s for tests |
| Reviewed committed release extract/hash/install/import/source identity | 130 exported files verified; independent target install passed, including exact Apache license bytes |
| Exact real6600 preflight | all40 finite source clips and original endpoints validated; no simulation/output directory |
| Newton2560env full restore | 6600 to6602; normal exit; original control/recovery/physics retained |

The five isolated CPU skips are the three opt-in CUDA full-cycle parity cases and two CUDA actuator cases; the source/CUDA gate runs them. Native has no missing-resource skips. Twelve warnings originate from the pinned Isaac Lab actuator effort_limit deprecation; no validation failure or tolerance change is hidden.

Runtime: Python3.12.16, Torch2.11.0+cu128, Newton1.6.1, Warp1.17.0, MuJoCo-Warp3.12.0; NVIDIA GeForce RTX4090. The index gate validates the staged installed package against approved dependencies, not a new cold download of the simulator environment.

Checkpoint SHA256: `339db1e41e541792eee56dbb7d3a906ae32a735396a10d93e43f6e7775290f7b`, iteration6600, unchanged before/after. This is the completed new server experiment, not the unavailable historical Windows checkpoint. Missing historical Newton velocity-limit settings restore false.

The two-iteration health window took 2.914136 s (about0.6863 iter/s); peak allocated/reserved memory 11.394737/13.968750 GiB, zero allocation retries/OOM. Real/imagined history,20 world-model loss/gradient observations,2 actor updates,40 critic gradient observations and final model tensors were finite. These two steps include startup/diagnostic effects and establish health only.

## Focused hook evidence

On the earlier clean hook commit `2f4a9657dd5c3db4167a4189f6221f4c85016ab1`, evaluation profiling ran64steps with40environments and192 cached/native state reads verified exactly. This is a bounded diagnostic, not all40 full-trajectory evaluation.

The planned10iteration/5warmup/no-cprofile comparison used the same6600 archive and original2560env shape. Five measured iterations took6.436272s on baseline `4341a495254ac230ced30ffc7a37d8476829a9b3` (production source equal to PR3 main) and6.494983s with explicit hooks: a single-pair +0.91% elapsed difference. Both measured peaks were11.394644/13.970703GiB and noOOM/retries occurred. This is not evidence of stable speedup or regression.

## Review and integration

One fresh independent whole-branch review identified one Important issue: the metadata-derived release omitted the Apache license for the adapted MuJoCo-Warp integrator. Both an archive-content regression and the isolated installed-wheel assertion reproduced the omission before the fix. The original text now lives in the declared package resources, unchanged at SHA256 `58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd`. Archive and installed-wheel checks verify that exact digest. The full post-fix suites above pass; no Critical/Important finding remains. PR #36 and the main Source checks runs provide the integration record.

Deferred minor: a bounded evaluation that raises after partial rollout can report zero measured steps/cache reads because counters publish on successful return. The error status remains failed, so it cannot become a successful evaluation. Successful profiling, learning and checkpoint semantics are unaffected.

No formal training or policy/physics research was added. RX-P2 matching real motions remain unavailable and nonblocking; existing private control diagnostics and public synthetic tests do not establish real RX-P2 tracking success.

## Decisions across the four PRs

| Decision | Reason and consequence if wrong |
|---|---|
| Keep ledger/logs in the existing private server evidence directory | Server-only work and retained acceptance evidence; deleting it would remove reproducibility evidence |
| Keep actuator delay primitives importable without native classes | CPU contracts cannot require Isaac Lab; eager coupling would break source CI/imports |
| Temporary safe-path script reexecution in PR1, removed by PR2 | Avoid package/script name shadowing during staged migration; keeping it permanently would recreate wrapper debt |
| Preserve historical controller wire identities, migrate at one ingress | Renaming a package is not a changed controller; a wrong mapping would accept/reject an incompatible checkpoint |
| Scope later CLI/compatibility/profiler/doc work to its assigned PR | Sequential independently accepted delivery; crossing scope obscures regressions |
| Retain operational checks in envs/diagnostics; fixtures in tests/helpers | Installed check CLI requires them; moving everything into tests breaks wheel operation |
| Preserve Gym names via actual preset factories | Retain correct implicit/recovery/evaluation defaults without forwarding classes; wrong defaults change task behavior |
| Retain actual optional model/replay mathematics | Names alone do not make math an alias; deletion would change numerical behavior |
| Reuse native/real6600 evidence after a resource-only review fix | All 126 executed Python blobs match the validated tree; source/CUDA, installed-wheel and committed-release gates rerun. Any runtime edit would invalidate this reuse |
| Keep policy quality, stable throughput and real RX-P2 motion acceptance outside this refactor | The review does not infer them from bounded compatibility checks; claiming them would exceed the evidence |

Current support/limits are in [the final checklist](../../engineering-acceptance.md). Historical experiment evidence is distinguished from new final-tree checks; full_clean coverage is not tracking success.
