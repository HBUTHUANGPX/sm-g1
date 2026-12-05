# Engineering finalization acceptance

The four-PR plan standardizes the original multi-robot ManagerBased implementation. All implementation, Git/PR actions and CPU/GPU acceptance execute on the four-4090 server. Private assets, the fixed runtime and completed experiments are preserved.

| Goal | Implementation | Acceptance |
|---|---|---|
| Standard installed package/imports | pyproject.toml, src/supermimic, CLI, absolute cross-package imports | PR33 merged; install/wheel, source/CUDA, native and real6600 gates passed |
| Robot-neutral commands/resources | cli/main, RobotPreset factories, named data adapter | PR34 merged; G1/synthetic preflight and native gates passed |
| One ownership/migration path | evaluation/metrics/reporting, migrations and Checkpointer.load | PR35 merged; transactional restore and old controller/RNG/config compatibility passed |
| Lifecycle observation, cohesive helpers | Runner/algorithm observers, MotionParser, TorqueSpeedCurve, shared reductions | e3021d5: 478 source/CUDA and 24 native passed; independent review addressed; failure-counter minor closed |
| Test/document/publication organization | tests/unit, robots, gpu; docs/archive; metadata-derived release | e3021d5: 473 CPU/5 expected CUDA skips in isolated wheel; exact original Apache license verified |

The frozen numerical reference remains d2ce05cc5ed74855d44fc376650bab6a19636b73. Behavioral digests/tolerances are not reset. Finite gradient checks remain. Observer diagnostics must not change snapshots, gradients, metrics or RNG. Native gates use real resource variables, both goals and G1 delay/partial-reset assertions.

The latest complete server acceptance targets `e3021d5a7194c5d1aa0bad4f0989bf2388025446`. Ruff, repository hygiene, all source/CUDA and native tests, isolated-wheel/index checks, real6600 preflight and bounded 6600-to-6602 restore were freshly rerun with exit 0. The [PR4 report](archive/results/2026-12-05-engineering-pr4.md) separates those new results from the original PR4 evidence and records the exact checkpoint hash. The former deferred failure-counter minor is closed by finally publication and the new passing regression. Cross-module private imports and the outdated evaluation docstring are also corrected in this revision. Earlier evidence remains in [PR1](archive/results/2026-12-05-engineering-pr1.md), [PR2](archive/results/2026-12-05-engineering-pr2.md) and [PR3](archive/results/2026-12-05-engineering-pr3.md). Historical counts do not validate the final tree.

## Decisions and boundaries

Operational native diagnostics stay installed because train --mode check uses them. Benchmark fixtures belong to tests/helpers. Gym names resolve actual preset factories. Real optional perception/replay mathematics remain isolated; importability does not establish native support for missing dependencies.

Robots train separate policies. Private RX-P2 asset/control evidence exists, but matching real motion is missing; real RX-P2 tracking training/resume/full-trajectory and policy-quality acceptance remain unverified. The synthetic fixture establishes integration, not a physical robot policy. More-than29 and continuous-joint checks are contract/FK coverage.

The completed new server6600 checkpoint is distinct from the inaccessible historical Windows checkpoint. This task uses it only for compatibility/bounded health checks. Strict/full_clean preserve existing protocols and original endpoints; full-clean coverage is not tracking success.

Short timing pairs do not establish stable speedup/regression. Formal training, policy/termination tuning, convergence, hardware validation, TN expansion, perception, new backends, DDP, heterogeneous batches, retargeting and cross-robot shared policies are outside scope.

## Reproduce the gates

Activate the pinned runtime and install this package. Use new private output directories. Set G1_TEST_URDF, G1_TEST_DATA_ROOT and SUPERMIMIC_NATIVE_DATA_ROOT to actual prepared resources and G1_TEST_DEVICE=cuda:0.

```bash
python -m ruff check src tests
SUPERMIMIC_CUDA_PARITY=1 pytest tests/unit tests/robots -q
pytest tests/gpu -q -ra
python .github/check_repository.py
python .github/check_index_checkout.py
supermimic evaluate --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-preflight" --dry-run
supermimic profile --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-health" --iterations 2 --warmup-iterations 0 --no-cprofile --verify-training-health
```

Profile iterations are additional bounded iterations: archive6600 targets6602. Train --iterations is the absolute total. The index gate installs a clean staged wheel against approved dependencies; it is not a cold-network reconstruction of the simulator runtime. The earlier [fresh-runtime recipe/evidence](archive/results/2026-12-02-engineering.md) and [cu128 pins](linux-cuda128.md) document that separate boundary.
