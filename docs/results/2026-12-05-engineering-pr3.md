# Engineering PR3: ownership and one checkpoint ingress

Validated execution tree: `4341a495254ac230ced30ffc7a37d8476829a9b3`; base PR2 merge `c3882cb72123a2bddfe23e03395212b0cbc817b7`. All work and validation ran on the four-4090 server using the pinned environment. This report contains no private assets or full logs.

## Changes

Evaluation reporting has one owner; constants/progress/action helpers live with their callers. Obsolete environment, trainer, config and joint-delay forwarding modules are removed. Gym task names resolve real preset factories. Benchmark helpers live in tests; operational native checks remain installed in `envs/diagnostics.py` because `train --mode check` needs them. G1 assertions are preset-owned.

`Checkpointer.load` is the single archive migration boundary. It returns structured `RunnerCfg`/settings while preserving the sparse ordered wire configuration and unknown fields. Training assembly uses structured configuration only. Historical controller aliases/defaults and missing-contract migration live in `learning/utils/migrations.py`. Per-device historical CUDA state is retained until the actual restore device is known. Normal CLI resume/init_weights reuse the already loaded payload. Incompatible restores remain transactional; saved learned action bounds restore with the policy.

## Acceptance

| Gate | Final result |
| --- | --- |
| Source and fixed-seed CUDA numerical/gradient/RNG regression | 465 passed |
| G1 and synthetic native integration | 24 passed, zero skipped |
| Isolated staged wheel, Ruff, hygiene, CPU suite | 460 passed, 5 expected CUDA skips |
| Real 6600 preflight | all 40 source clips validated |
| Newton 2560-env restore | iteration 6600 to 6602; normal exit |

The five CPU skips are three opt-in CUDA parity cases and two CUDA-only cases, covered by the source/CUDA gate. Native evidence includes both goals, delay/selective reset, synthetic non-prefix actions, order permutations, fixed servo, short training/resume and both evaluation profiles. No tolerance or frozen behavior digest was relaxed.

Checkpoint SHA256: `339db1e41e541792eee56dbb7d3a906ae32a735396a10d93e43f6e7775290f7b`; unchanged before/after. This is the completed server experiment, not the unavailable home-machine checkpoint. Historical missing Newton velocity-limit settings remain false.

The synchronized two-iteration diagnostic window took 2.9378 s; peak allocated/reserved memory 11.3947/13.9688 GiB, zero allocation retries/OOM. Collected and imagined history, losses, gradient diagnostics and final parameters were finite. This is bounded health evidence, not stable throughput or policy quality.

## Review and decisions

Independent server-only review identified three Important findings. CUDA RNG selection at CPU ingress, duplicate archive reads, and obsolete supported-interface promises are fixed. The two code findings have RED-to-GREEN regressions followed by the full green source/CUDA suite; native/wheel/6600 gates were rerun on the final committed code. No unresolved Critical/Important findings or deferred minor findings remain. The reviewer did not rerun native checks; the recorded server gates provide that evidence.

Decisions: retain operational native diagnostics in the installed package; preserve Gym names through actual preset factories; retain real optional latent-perception/replay mathematical operations whose names alone do not make them aliases. Deleting these would break supported checks or numerical behavior. Wider profiler/test/documentation consolidation belongs to PR4. RX-P2 real-motion data remains unavailable and nonblocking; no real tracking-quality claim is made.

CI additionally exposed a console-pytest collection difference: `tests.helpers` was unavailable when the interpreter did not initially include the repository root. Reproduced on the server, then fixed using a standard root `tests/conftest.py` with the shared GPU marking policy. No `sys.path` mutation is used. Bare `pytest` now passes all 465 source/CUDA tests; installed execution source remains identical to the validated revision above.
