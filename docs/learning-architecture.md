# Learning ownership and compatibility

The six-batch restructuring starts at d2ce05c. The [acceptance report](results/2026-12-03-learning-restructure.md) distinguishes fixed-input equality from native integration and performance observations.

Trainer owns models, optimizers and training counters. ReplayBuffer owns the single ring storage and sampler caches; helpers receive references rather than copying storage. The environment remains owned by application composition, and the training adapter closes its native environment. RobotSpec and TaskLayout define identity, ordering and dimensions. Constructor defaults are legacy compatibility, not robot inference.

| Canonical location under supermimic | Responsibility |
|---|---|
| learning/networks/normalization, layers, mlp | Pure network operators and normalization |
| learning/networks/factory | Ordered model construction |
| learning/modules/{policy,critic,world_model} | Proprioceptive domain modules and model mathematics |
| learning/modules/perception | Optional perception/recurrent branch, isolated from the core path |
| learning/storage/{replay_buffer,schema,indexing,sampling} | Sole replay storage owner and sampling operations |
| learning/replay | Finite compatibility facade for historical imports |
| learning/utils | Checkpointing, distributed context, logging/profiling and tensor helpers |
| learning/trainer | Training sequence, diagnostics sampling, mutable learning ownership |
| learning/updates/collection, world_model, actor_critic | Compatibility operation modules used by the explicit algorithm facade |
| learning/interfaces | Static consumed fields and side effects; no runtime contexts |
| learning/metrics | Aggregate already-computed values; no sampling or RNG |
| learning/checkpoint | Snapshot/restore and atomic serialization; resume differs from weight initialization |
| contracts/execution | Ordered identity and execution compatibility |
| envs/control_contract | Native controller snapshot outside the hot path |
| runtime/preparation, provenance | Input validation and source evidence, respectively |
| runtime/configuration | Restore settings, backend selection, sectioned task arguments |
| cli/train | parse_arguments, run_prepare/check/train/evaluate, resource ownership |

Supported application execution is proprioceptive ManagerBased training, recovery, restore, weight initialization and fixed trajectory evaluation. Historical recurrent/perception model mathematics and PMG/mixed replay helpers remain for compatibility and mathematical tests, not native deployment: camera, motion_sharding and rollout_archive implementations are absent. Unsupported selectable CLI combinations and perception checkpoint restoration fail before simulation starts. TrainingConfig stays flat and serialized fields remain readable.

Finite compatibility imports are learning.models model classes, learning.replay.ReplayBuffer, learning.trainer.Trainer, the three old update modules, learning.perception, and the former runtime.configuration function exports. These are thin exports only; production code uses modules, storage and the explicit algorithm facade. There are no dynamic module aliases. Trainer train/run_healthcheck/checkpoint/save_checkpoint/load_checkpoint/load_weights and Replay add/sample_windows/sample_starts/clear/close retain their interfaces. Saved network state_dict names, order, initialization RNG and optimizer parameter ordering are covered by baseline comparisons.

Resume restores optimizer/normalizer/counters/RNG and refills Replay; it does not restore the full simulator. init_weights starts fresh optimizer/counters/RNG. Robot order and execution semantics are compatibility constraints; content provenance is recorded separately, not treated as blanket incompatibility.

Existing public commands and task JSON sections are unchanged. Use scripts/supermimic.py for prepare/check/train/evaluate (and --resume or --init-weights as appropriate); scripts/supermimic.py evaluation-job provides full trajectories, and scripts/run_g1_evaluation.py preserves the fixed all-40 G1 preset. See the repository README and [robot onboarding guide](robot-onboarding.md) for asset/data inputs. A robot still supplies a specification, asset factory, necessary adapter and task preset, without modifying Trainer/Replay mathematics.

Frozen comparisons load the baseline from Git history; CI fetches history. Release-only directories explicitly skip those comparisons. No duplicate production implementation is shipped. Source tests run with python -m pytest -q mimic_baseline/tests/g1; SUPERMIMIC_CUDA_PARITY=1 opts into the same full-cycle fixture on CUDA. Native tests remain separate. The deterministic transition fixture is a learning test, not a substitute for native physics.

Behavior fingerprints protect bodies, including inverse owner-field extraction for Replay. They do not independently prove helper defaults or delegation bindings; semantic sample/RNG tests and interface checks provide that evidence.
