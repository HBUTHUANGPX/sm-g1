# Engineering PR1 acceptance — standard packaging

Baseline `7d12c6bd802e0ad816082f6e01997be3e6a264f9`; verified implementation
`0f1582a21a8066188a7f704de473bececadcf50b`. All edits, Git operations and tests
were executed on the authorized four-RTX-4090 server. Runtime: Python 3.12.16,
Torch 2.11.0+cu128, Newton 1.6.1, Warp 1.17.0, MuJoCo-Warp 3.12.0.

The original ManagerBased/Runner/Replay implementation is now an installed
`src/supermimic` package. Editable install and isolated wheel install work outside
the checkout. Cross-package imports are absolute, no parent-relative imports or
manual Python path insertion remain. Ruff, publication hygiene and staged-index
checks pass. LICENSE/NOTICE are shipped in the wheel. CPU layers import without
loading Isaac Lab, Omni or Warp. Evaluation validation no longer imports the CLI.

| Final-tree check | Result |
| --- | --- |
| `pytest tests/unit tests/robots` with CUDA parity enabled | 429 passed |
| `pytest tests/g1_gpu tests/native_robot_gpu` with actual private resources | 24 passed, 0 skipped |
| staged-wheel CPU gate | 424 passed, 5 skipped |
| real formal checkpoint preflight and bounded native resume | passed, 6600 → 6602 |

The five CPU-gate skips are three opt-in CUDA parity cases and two GPU-only
kinematics cases. The separate GPU run executed the relevant checks. The 12
native warnings are existing Isaac Lab actuator-field deprecations. Synthetic
native checks include actual prepare/check/2-iteration training/resume, partial
reset and both full-trajectory protocols, for both goal modes. They establish
infrastructure integration, not a second real robot's tracking quality.

The exact completed server formal checkpoint has SHA256
`339db1e41e541792eee56dbb7d3a906ae32a735396a10d93e43f6e7775290f7b`, saved iteration
6600. It is not the unavailable historical home-machine checkpoint. Native
resume retained 2560 environments and every original network/control/recovery
setting; only target iteration and output directory differed. Source checkpoint
hash remained unchanged. Observations, loss, gradients and final parameters were
finite; allocation retries/OOM counters remained zero. Two measured iterations
including final checkpoint I/O took 2.986 s; peak allocated/reserved memory was
11.393/13.967 GiB. Health instrumentation and this tiny window do not establish
stable throughput. The earlier wrapper-only run reached 6602 but lost diagnostic
hooks during interpreter replacement; that evidence was rejected and rerun after
a regression test reproduced and fixed the issue.

Independent review found controller serialized-identity changes, missing console
export, wheel isolation/import-time root lookup and release metadata omissions.
All important findings were reproduced and fixed. The frozen numerical reference
remains `d2ce05cc5ed74855d44fc376650bab6a19636b73`; only its import namespace is
adapted, not its numerical expectations or RNG checks.

Stage decisions: keep lightweight CPU actuator imports; retain temporary script
compatibility only until PR2; preserve historical controller wire identities
until central migration in PR3; reserve CLI/migration/profiler/test-organization
work for PR2–PR4. Private resources, source/company materials, credentials and
full logs remain outside Git. No new formal training or policy/physics research.
