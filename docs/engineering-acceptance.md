# Engineering acceptance — Issue #38 V3

Issue #38 refines the existing multi-robot ManagerBased implementation in four sequential PRs. All repository changes, Git/PR operations and CPU/CUDA/native acceptance ran on the authorized four-RTX-4090 server. Private inputs, the pinned runtime and completed experiments were preserved.

## Stage results

| Stage | Change and implementation | Source/CUDA | Isolated wheel CPU | Native GPU | Integration |
|---|---|---:|---:|---:|---|
| PR1 | Evergreen documentation/publication; one generic Gym task; named layout dimensions and split contract validation | 477 passed | 472 passed / 5 CUDA skips | 26 passed / 0 skipped | #39, main 0a3bf830f7dee829ae1db267e35b135971e747cf |
| PR2 | Initialization-time tensor selectors and native handles; import ownership and AST guards | 481 passed | 476 passed / 5 CUDA skips | 26 passed / 0 skipped | #40, main e978c7facdc592812b595941b59548e31131b108 |
| PR3 | math/tasks separation; injected collision services; robot presets/synthetic package; envs ownership | 484 passed | 479 passed / 5 CUDA skips | 27 passed / 0 skipped | #41, main b5408875d18b9d272a87a5de982b442048fbc860 |
| PR4 | Thin CLI, shared runtime workflows/evaluation/experiments, developer commands and final documentation | 485 passed | 480 passed / 5 CUDA skips | 27 passed / 0 skipped | #42; executable candidate 6f787daf84459ca3945c2aba872eb81d9ee864ec |

Each stage passed Ruff, repository hygiene, isolated staged-wheel gates and independent review before integration. Each also passed the real6600 preflight and bounded 2560-env recovery gate. PR2's native/restore evidence targets 5dd606f before the final invalid-actuator early-validation-only fix; the final source and wheel suites include that fix. PR4 reruns all native coverage on the final executable implementation. Test count changes include the explicitly removed publication-license assertion and new registration/default/architecture regressions; no frozen numerical digest or tolerance was reset.

PR4's independent review corrected two stale release imports after the cli/dev move. Queue tests caught and corrected use of the injected evaluator. Eight console command help routes passed. Two end-of-file formatting findings were corrected. No remaining review blocker was identified.

## Final executable-tree verification

Source/CUDA and the first isolated-wheel gate validated the candidate tree subsequently committed as 6f787daf84459ca3945c2aba872eb81d9ee864ec. Native, preflight and restore then ran on that clean commit. The isolated-wheel gate was rerun after the acceptance-document update (480 passed, 5 expected CUDA skips); subsequent edits only clarify prose and source locations. All acceptance-document changes leave src/, tests/ and .github/ unchanged. The PR's final CI validates its final head; merge verification compares the entire merged tree to the accepted PR head. Historical e3021d5 evidence is retained in [the earlier PR4 report](archive/results/2026-12-05-engineering-pr4.md), not counted as V3 test evidence.

Source/CUDA completed with 485 passed and zero skips. The isolated wheel's five skips are intentional CPU-only exclusions: two CUDA actuator cases and three opt-in fixed-runtime training parity cases. They execute in the CUDA suite. Native GPU completed with 27 passed and zero skips, exceeding the issue's original 24-test baseline with generic Gym recipe, evaluation-config rejection and public-base-configuration coverage. Native coverage retains G1 delay/partial reset, both goals and synthetic preparation/control/FK/train/resume/evaluation.

The frozen numerical/gradient/optimizer/RNG reference remains d2ce05cc5ed74855d44fc376650bab6a19636b73. Gradient checks remain enabled. Shared training/rollout mathematics, network state-dict keys, initialization order, control and recovery semantics are unchanged.

The former bounded-evaluation failure-counter minor remains closed: finally publishes actual measured_steps and checked_reads after exceptions, with its regression retained in the complete suite.

## Real-checkpoint compatibility and health

The checkpoint is the completed new server recovery experiment's model_6600.pt, saved iteration 6600, SHA256:

`339db1e41e541792eee56dbb7d3a906ae32a735396a10d93e43f6e7775290f7b`

It is not the inaccessible historical home-machine archive. CPU preflight exited 0 and resolved G1/Newton, recovery enabled, grouped delayed_pd (maximum delay 4), reference FK, seed 0, strict protocol version 2 and all 40 original unpadded clips.

The original runner restored that archive and executed only two additional iterations, 6600 to 6602, with 2560 environments. Preflight and profile both exited 0. Training health passed: real/imagined histories, reported losses, gradient norms and final parameters were finite. There were zero allocator retries and zero OOM events.

Measured two-iteration time: 2.927836485 seconds (about 0.683 iterations/s); replay refill: 3.769021887 seconds. Peak allocated/reserved memory: 11.394737/13.968750 GiB. This no-warmup health window is not stable performance evidence or a policy-quality assessment. Full logs, manifests, checkpoint and isolated short-run outputs remain in the private issue acceptance workspace.

Runtime: Python 3.12.16, Torch 2.11.0+cu128, Newton 1.6.1, Warp 1.17.0, mujoco-warp 3.12.0, NVIDIA driver 570.153.02, RTX 4090. Isaac Lab stays pinned at e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4 (v3.0.0); no shared runtime/driver changes were made.

## Ownership and compatibility

- One registered SuperMimic-Tracking-v0 accepts the selected robot and task recipe; the public base defaults to synthetic. Omitted controllers resolve through RobotPreset; explicit settings remain authoritative.
- math/ owns generic FK/rotations; tasks/tracking/ owns analytic task/recovery mathematics and receives native collision services by injection.
- robots/preset.py defines the preset contract, registry.py registers factories, and each robot owns description/asset/data adaptation. envs/ contains core, actuators, physics, configs, mdp and inspection.
- runtime/workflows.py owns preparation and ManagerBased execution lifetimes. runtime/evaluation.py shares single evaluation, job and queue orchestration; runtime/experiments.py owns pinned experiments. Thin CLI modules only parse/route; profile and release live in cli/dev/.
- Checkpointer.load remains the sole legacy migration ingress. Historical and current grouped controller identities normalize there. Resume restores training state and refills replay; weights initialization starts new optimizers/counters. Removed Python module aliases are not an arbitrary-pickle compatibility promise.

See [architecture](architecture.md), [repository layout](repository-layout.md), [robot onboarding](robot-onboarding.md) and [supported scope](supported-scope.md).

## Reproduce

Activate the pinned runtime and installed package. Set G1_TEST_URDF, G1_TEST_DATA_ROOT, SUPERMIMIC_NATIVE_DATA_ROOT and G1_TEST_DEVICE=cuda:0 to actual approved resources. Keep the frozen reference commit locally available. Use unique private output directories.

```bash
python -m ruff check src tests
python .github/check_repository.py
SUPERMIMIC_CUDA_PARITY=1 pytest -q tests/unit tests/robots
pytest -q tests/gpu -ra
python .github/check_index_checkout.py
supermimic evaluate --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-preflight" --dry-run
supermimic profile --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-health" --iterations 2 --warmup-iterations 0 --no-cprofile --verify-training-health
```

Stage the intended tree before the index gate; it builds an isolated wheel from that index with approved CPU dependencies. Profile iterations are additional (6600 to 6602); train --iterations is an absolute target. The index gate does not claim a cold-network rebuild of the entire simulator; see [runtime reproduction](archive/results/2026-12-02-engineering.md) and [cu128 pins](linux-cuda128.md).

## Limits and stop condition

Robots train separate policies. RX-P2 private asset/control diagnostics exist, but matching real motion remains unavailable; real RX-P2 tracking train/resume/full-trajectory acceptance is unverified. Synthetic integration does not establish a physical robot policy. More-than-29 and continuous-joint checks are contract/FK evidence.

Strict/full_clean and original trajectory endpoints are preserved; full_clean coverage is not tracking success. This task adds no formal training, policy/termination tuning, convergence claim, dataset rebuilding, retargeting, perception, TN, backend, DDP, heterogeneous batching or cross-robot shared policy. Historical Newton/PhysX diagnostics do not establish physical equivalence.

The task stops after the four reviewed PRs are merged, final CI passes and local/remote main plus merged-tree equality are verified. No follow-on strategy or architecture work is implied.
