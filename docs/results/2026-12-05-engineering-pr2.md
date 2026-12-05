# Engineering PR2: one installed, preset-driven workflow

Validated source: `a9d96edfad0bd809421ed7c47bb834c847aa60ac`; baseline PR1 merge `040d574203dc812f6f46c49d3c78d912b1c5de7c`.

All modifications, Git operations and checks ran on the four-4090 server with the existing pinned environment. No private assets, checkpoints, full logs or credentials are published.

## Implementation

- Installed `supermimic` / `python -m supermimic` routes train, evaluate, eval-job, eval-after-run, experiment, profile, release and assets. The twelve historical script wrappers are removed.
- RobotPreset owns resource locations and source-catalog validation. Explicit normalized NPZ/YAML uses the same MotionLib, RobotSpec and task binding as execution. The LAFAN1 converter accepts ordered robot contracts; its original resampling math is unchanged.
- Asset converters accept robot selection and explicit inputs/outputs. The pinned downloader remains G1-only; it does not obtain unauthorized robot data.
- Shared delayed PD and kinematics use neutral names. Historical serialized controller identities remain stable pending PR3's migration consolidation.
- Experiment gates verify actual catalog names/counts and robot-specific checkpoint formats. G1 still validates the fixed forty-clip source preset; synthetic catalogs retain their own lengths/names.
- Installed-source files are included in release-integrity validation.

## Server evidence

| Gate | Result |
| --- | --- |
| Source + fixed-seed CUDA numerical/gradient/RNG tests | 457 passed |
| G1 + synthetic native GPU integration | 24 passed, zero skipped |
| Isolated staged-wheel install, hygiene, Ruff and CPU tests | 452 passed, 5 expected skips |
| Installed CLI help routes | 13 passed |
| Real 6600 checkpoint preflight | passed; all 40 source clips validated |
| Native Newton 2560-env resume | iteration 6600 to 6602, normal exit |

The five isolated CPU skips are the three opt-in CUDA parity cases and two CUDA-only cases, separately covered by the source/CUDA run. Native integration retains both goal modes, non-prefix actions, data/URDF/simulator permutations, fixed servo, selective reset and strict/full_clean original-length evaluation.

Real checkpoint SHA256: `339db1e41e541792eee56dbb7d3a906ae32a735396a10d93e43f6e7775290f7b`. It is the completed server formal run, not the unavailable historical home-machine checkpoint. Hash unchanged before/after validation. Missing historical velocity-limit settings remain disabled on restore.

The bounded two-iteration diagnostic window took 3.2508 s, peak allocated/reserved 11.3930/13.9668 GiB, zero allocation retries/OOM. Losses, clipped gradient diagnostics, collected/imagined history and final parameters were finite. This is health evidence, not a stable throughput or policy-quality claim.

## Limits and remaining planned work

RX-P2 still lacks matched real motion data. Explicit-input validation reports this requirement; synthetic/native infrastructure evidence does not establish real RX-P2 tracking quality. PR3 owns compatibility/report/validation consolidation; PR4 owns profiler hooks, final test layout and documentation reconciliation.

Independent server-only review found two Important defects: explicit asset overrides were not consistently consumed by execution/provenance, and prepared synthetic defaults were unavailable to read-only dry-run. Both have RED→GREEN regression tests and are fixed in the validated source. No Critical or unresolved Important findings remain.
