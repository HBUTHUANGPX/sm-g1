# Repository layout

The original ManagerBased path is the sole active training implementation.

| Directory/file | Responsibility |
|---|---|
| pyproject.toml | Package discovery, dependencies, console entry, Ruff and pytest settings |
| src/supermimic/ | Installable multi-robot implementation; see architecture ownership |
| src/supermimic/math/, tasks/tracking/ | Generic geometry versus tracking mathematics; no native imports |
| src/supermimic/envs/ | core, actuators, physics, configs, mdp and inspection packages |
| src/supermimic/robots/ | Preset contract/registry and g1, rxp2, synthetic packages |
| src/supermimic/runtime/, cli/ | Runtime workflows and thin command parsers; development tools in cli/dev |
| tests/unit/ | Simulator-free algorithms, contracts, config, data, CLI and numerical regressions |
| tests/robots/g1/, rxp2/, synthetic/ | Preset-specific shape/order/control-contract checks |
| tests/gpu/ | CUDA/Isaac Lab/Newton integration, marked gpu at collection |
| tests/helpers/ | Shared test fixtures and independent benchmark/reference checks |
| IsaacLab/ | Pinned v3.0.0 upstream submodule; project adaptations stay outside it |
| .github/ | Source CI, tracked-publication hygiene and isolated staged-wheel gate |
| docs/ | Current architecture, operation, configuration, support and acceptance |
| docs/archive/results/, archive/superpowers/ | Historical evidence and implementation plans |

Data, environments, caches, logs, checkpoints, local JSON and private assets live in an authorized private persistent workspace outside the tracked tree. Existing ignored material is preserved.

Publication is derived from the package discovery/resource declarations in `pyproject.toml` and tracked Git objects. `supermimic release` exports committed installable sources/resources plus SHA256 manifest, independent of uncommitted files. `.github/check_repository.py` permits reviewed repository roles (package, Python tests, docs/CI) while rejecting generated, sensitive, nonregular or oversized artifacts. The redundant manually enumerated publication list is removed.

The index gate installs exactly staged package files into an isolated environment and runs hygiene, lint and CPU tests using approved dependencies. It rejects source/tests absent from the index. Native and real-checkpoint acceptance run separately on the four-4090 server.

See [architecture](architecture.md), [learning owners](learning-architecture.md) and [robot onboarding](robot-onboarding.md). Historical standalone `supermimic_g1`, `mimic_baseline` import paths and root scripts are retired; use installed `supermimic` commands.
