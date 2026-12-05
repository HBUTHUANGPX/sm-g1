# SuperMimic learning rework verification, 2026-12-04

The original ManagerBased CLI now constructs ModelBasedRunner from the resolved task, data, execution and learning configuration. The historical Trainer constructor remains available to injected callers. The algorithm owns collection, world-model fitting, imagined actor/critic updates and optimizer state. The runner owns iteration and scheduling. Logging, checkpoint restoration and replay storage have separate owners. [Learning architecture](../../learning-architecture.md)

## CPU evidence

The G1 source suite passed **396 tests with 9 skipped** on Darwin, Python 3.13.14 and PyTorch 2.15.0 (CPU, CUDA runtime unavailable). The clean-index gate builds a local clone from staged Git objects, runs repository hygiene and repeats the source suite. The CI workflow targets Ubuntu, Python 3.12 and CPU PyTorch 2.11.0.

| Check | What it exercises |
|---|---|
| Frozen training cycles | Synthetic, G1 and G1 recovery layouts with deterministic tensor transitions. Checks model initialization, optimizer updates, RNG, metrics and checkpoint behavior against the prior implementation in Git history. |
| Optional learning mathematics | Synthetic sensor tensors for latent and recurrent modes and generated-reference cleanup. |
| Structured production assembly | The real CLI construction function builds a synthetic actor with one 11-wide tanh layer, latent width 4 and action bound 0.75. The algorithm uses Adam betas (0.81, 0.93), gradient norm cap 0.37 and a 35-step replay ring. A CPU update creates optimizer moments. The test saves, reconstructs, verifies action equality, invokes the generic evaluation entry with a fixture rollout callback, then resumes for a second update. |
| Fixed evaluation preflights | Source-data G1 preflight validates a custom 9-wide policy against a generated 40-clip CSV catalog. The normalized-input preflight validates a second custom policy with generated robot assets and motion. |
| Historical checkpoint wire format | Default key order and values, sparse and unknown metadata, small-model critic widths, original action-limit extension, backend defaults, incompatible extension rejection and resume restrictions. |
| Failure atomicity | Existing Phase 4 tests reject malformed network, optimizer, progress, sampler, environment and RNG payloads before writing live learner state. |

## Reproduction and limits

Run `python -m pytest mimic_baseline/tests/g1 -q -rs`, `python .github/check_repository.py` and `python .github/check_index_checkout.py` with torch, numpy, pytest, pyyaml and gymnasium installed. The staged checkout needs the frozen baseline in Git history.

Four skipped tests require the external native G1 URDF, two require CUDA for actuator checks, and three opt into fixed-runtime GPU training-cycle parity. These CPU fixtures use generated data and checkpoints. Native Isaac Lab environment execution, GPU parity, production-checkpoint recovery, all-40 tracking results and training throughput remain unverified for this rework. The external acceptance path uses the deployed G1 runtime, the actual recovery checkpoint and the fixed all-40 strict/full-clean evaluation entry point. Historical training and evaluation results remain in their dated reports.

The Phase 5 review regressions verify sparse asset relocation across a second load, historical controller defaults, direct dataclass validation before model allocation or RNG consumption, and rejection of duplicate orientation aliases in one input source.

The final review regressions restore thresholds 0.30 and 0.70 at the shared train/evaluate MDP constructor and check checkpoint provenance. Both import modes accept the same sparse G1 tensor fixture with omitted historical settings, preserve the ordered raw record, and reject incompatible height-scan geometry before installing model state.
