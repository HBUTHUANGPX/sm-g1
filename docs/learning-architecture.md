# Learning ownership and compatibility

The six-batch restructuring starts at d2ce05c. The [acceptance report](results/2026-12-03-learning-restructure.md) distinguishes fixed-input equality from native integration and performance observations.

SuperMimicAlgorithm owns the models, optimizers, observation history and update counters. ModelBasedRunner owns iteration and fractional collection progress. ReplayBuffer owns the single ring storage and sampler caches; helpers receive references rather than copying storage. The environment remains owned by application composition, and the training adapter closes its native environment. RobotSpec and TaskLayout define identity, ordering and dimensions. Constructor defaults are legacy compatibility, not robot inference.

| Canonical location under supermimic | Responsibility |
|---|---|
| learning/networks/normalization, mlp | Pure network operators and normalization |
| learning/networks/factory | Ordered model construction |
| learning/modules/{policy,critic,world_model} | Proprioceptive domain modules and model mathematics |
| learning/modules/perception | Optional perception/recurrent branch, isolated from the core path |
| learning/storage/{replay_buffer,schema,indexing,sampling} | Sole replay storage owner and sampling operations |
| learning/algorithms/supermimic | Collect executed transitions, fit dynamics, imagine trajectories and optimize actor and critic |
| learning/algorithms/supermimic_perception | Optional sensor conditioning, recurrent burn-in, decoder losses and generated-reference scopes |
| learning/runners/model_based_runner | Warmup, update order, healthcheck, log/save/evaluation cadence |
| learning/utils/logger | Pending metrics, distributed reductions and timed logging |
| learning/utils/checkpoint | Atomic snapshots, distributed RNG/samplers, validated full and weights-only restoration |
| learning/env/vec_env and envs/adapter | Typed observation and transition boundary and managed statistics |
| learning/trainer and runtime/training | Compatibility constructor and binding of the environment, services and checkpoint contract |
| contracts/execution | Ordered identity and execution compatibility |
| envs/control_contract | Native controller snapshot outside the hot path |
| runtime/preparation, provenance | Input validation and source evidence, respectively |
| runtime/configuration | Restore settings, backend selection, sectioned task arguments |
| cli/train | parse_arguments, run_prepare/check/train/evaluate, resource ownership |

Supported application execution is proprioceptive ManagerBased training, recovery, restore, weight initialization and fixed trajectory evaluation. Historical recurrent/perception model mathematics and PMG/mixed replay helpers remain for compatibility and mathematical tests, not native deployment: camera, motion_sharding and rollout_archive implementations are absent. Unsupported selectable CLI combinations and perception checkpoint restoration fail before simulation starts. TrainingConfig stays flat and serialized fields remain readable.

The public learning package exports models, configuration, storage, services and the runner. The compatibility Trainer constructor accepts the original injected components. Collection and updates are available on its algorithm, and standalone weight import is available on its checkpointer. The native train and evaluation paths share the policy action limit. Legacy checkpoints default to 20. A nondefault limit is saved in the optional learning section and restored for both training and inference.

Resume restores optimizer/normalizer/counters/RNG and refills Replay; it does not restore the full simulator. init_weights starts fresh optimizer/counters/RNG. Robot order and execution semantics are compatibility constraints; content provenance is recorded separately, not treated as blanket incompatibility.

Existing public commands and task JSON sections are unchanged. Use scripts/supermimic.py for prepare/check/train/evaluate (and --resume or --init-weights as appropriate); scripts/supermimic.py evaluation-job provides full trajectories, and scripts/run_g1_evaluation.py preserves the fixed all-40 G1 preset. See the repository README and [robot onboarding guide](robot-onboarding.md) for asset/data inputs. A robot still supplies a specification, asset factory, necessary adapter and task preset, without modifying Trainer/Replay mathematics.

Frozen comparisons load the baseline from Git history; CI fetches history. Release-only directories explicitly skip those comparisons. No duplicate production implementation is shipped. Source tests run with python -m pytest -q mimic_baseline/tests/g1; SUPERMIMIC_CUDA_PARITY=1 opts into the same full-cycle fixture on CUDA. Native tests remain separate. The deterministic transition fixture is a learning test, not a substitute for native physics.

The Git-index checkout gate exercises only tracked sources. The CPU fixtures compare model initialization, complete optimizer cycles, checkpoint restoration, metrics, gradients and RNG against the frozen implementation.
