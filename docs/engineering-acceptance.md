# Engineering finalization acceptance

The four-PR plan standardizes the original multi-robot ManagerBased implementation. All implementation, Git/PR actions and CPU/GPU acceptance execute on the four-4090 server. Private assets, the fixed runtime and completed experiments are preserved.

| Goal | Implementation | Acceptance |
|---|---|---|
| Standard installed package/imports | pyproject.toml, src/supermimic, CLI, absolute cross-package imports | PR33 merged; install/wheel, source/CUDA, native and real6600 gates passed |
| Robot-neutral commands/resources | cli/main, RobotPreset factories, named data adapter | PR34 merged; G1/synthetic preflight and native gates passed |
| One ownership/migration path | evaluation/metrics/reporting, migrations and Checkpointer.load | PR35 merged; transactional restore and old controller/RNG/config compatibility passed |
| Lifecycle observation, cohesive helpers | Runner/algorithm observers, MotionParser, TorqueSpeedCurve, shared reductions | 477 source/CUDA and24 native passed; independent review addressed; PR36 integration record |
| Test/document/publication organization | tests/unit, robots, gpu; docs/archive; metadata-derived release | 472 CPU/5 CUDA skips in isolated wheel; 130-file release installed/verified with original Apache license |

The frozen numerical reference remains d2ce05cc5ed74855d44fc376650bab6a19636b73. Behavioral digests/tolerances are not reset. Finite gradient checks remain. Observer diagnostics must not change snapshots, gradients, metrics or RNG. Native gates use real resource variables, both goals and G1 delay/partial-reset assertions.

The [PR4 report](archive/results/2026-12-05-engineering-pr4.md) states its exact runtime and packaging revisions, test counts, isolated-wheel result, real6600 hash and resume evidence. Its resource-only review fix leaves all 126 executed Python files unchanged; source/CUDA and packaging gates were rerun. The deferred minor failure-counter diagnostic is documented there. Earlier evidence remains in [PR1](archive/results/2026-12-05-engineering-pr1.md), [PR2](archive/results/2026-12-05-engineering-pr2.md) and [PR3](archive/results/2026-12-05-engineering-pr3.md). Historical counts do not validate the final tree.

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
