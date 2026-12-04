# Learning ownership and compatibility

The ManagerBased CLI builds one ModelBasedRunner. The [rework verification report](results/2026-12-04-learning-rework.md) describes the CPU coverage. The [earlier restructure report](results/2026-12-03-learning-restructure.md) records the preceding implementation.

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
| runtime/configuration | Resolve JSON and explicit CLI options, task/data/execution settings and RunnerCfg |
| cli/train | parse_arguments, run_prepare/check/train/evaluate, resource ownership |

Supported application execution is proprioceptive ManagerBased training, recovery, restore, weight initialization and fixed trajectory evaluation. Historical recurrent/perception model mathematics and PMG/mixed replay helpers remain for compatibility and mathematical tests, not native deployment: camera, motion_sharding and rollout_archive implementations are absent. Unsupported selectable CLI combinations and perception checkpoint restoration fail before simulation starts. The historical flat TrainingConfig describes the checkpoint wire format and supports the injected compatibility Trainer. Production model and optimizer assembly reads RunnerCfg.

### Configuration and checkpoints

`runtime.configuration.resolve_run` resolves TaskCfg (robot, joints and controller), DataCfg (asset and motion paths), ExecutionCfg (backend and execution choices), and RunnerCfg (learning and schedule). For fresh runs, the CLI applies the architecture preset, sectioned JSON and explicit arguments in that order. Historical algorithm spellings such as `wm_batch` bind to their typed field. The small preset uses two 64-wide layers in the actor and world model and keeps the critic widths at 256 and 128. Fresh Newton enables velocity limits by default. An older Newton checkpoint that omits the field restores with the limits disabled.

Example JSON fragment for a new run:

```json
{
  "actor": {"hidden_dims": [128, 64], "activation": "elu"},
  "algorithm": {"optim": {"actor_betas": [0.9, 0.95], "max_grad_norm": 0.5}},
  "replay": {"buffer_steps": 512, "warmup_steps": 64}
}
```

`learning.config.serialization` decodes ordered historical records and preserves unknown fields. The default checkpoint retains its outer keys and flat configuration. Nondefault settings that the flat configuration cannot represent are written under `learning.version = 1`. Loading supports the earlier unversioned actor action limit. Source-data and normalized-input evaluation preflights construct the saved policy on CPU. Generic evaluation, full resume and weights-only import check the same saved settings. Explicitly changed runner schedule or location fields can be added to a sparse checkpoint.

Policy.forward maps normalized goal and proprioceptive history to an action. Collection and imagination apply their own exploration noise and action bounds around the shared forward call. This preserves optional sensor hooks and the historical RNG sequence.

The public learning package exports models, configuration, storage, services and the runner. The compatibility Trainer constructor accepts the original injected components. Collection and updates are available on its algorithm, and standalone weight import is available on its checkpointer. The native train and evaluation paths share the policy action limit. Legacy checkpoints default to 20. A nondefault limit is saved in the optional learning section and restored for both training and inference.

Resume restores optimizer/normalizer/counters/RNG and refills Replay; it does not restore the full simulator. init_weights starts fresh optimizer/counters/RNG. Robot order and execution semantics are compatibility constraints; content provenance is recorded separately, not treated as blanket incompatibility.

Existing public commands and task JSON sections are unchanged. Use scripts/supermimic.py for prepare/check/train/evaluate (and --resume or --init-weights as appropriate); scripts/supermimic.py evaluation-job provides full trajectories, and scripts/run_g1_evaluation.py preserves the fixed all-40 G1 preset. See the repository README and [robot onboarding guide](robot-onboarding.md) for asset/data inputs. A robot still supplies a specification, asset factory, necessary adapter and task preset, without modifying the shared algorithm or replay implementation.

Frozen comparisons use git archive on the pinned baseline commit. They require that commit in local Git history. CI fetches history. Source tests run with python -m pytest -q mimic_baseline/tests/g1; SUPERMIMIC_CUDA_PARITY=1 opts into the same full-cycle fixture on CUDA. Native tests remain separate. The deterministic transition fixture is a learning test, not a substitute for native physics.

The Git-index checkout gate exercises only tracked sources. The CPU fixtures compare model initialization, complete optimizer cycles, checkpoint restoration, metrics, gradients and RNG against the frozen implementation.

### MDP settings in task JSON and checkpoints

A task configuration can override fields in `mdp.reward`, `mdp.noise`,
`mdp.domain_randomization` and `mdp.recovery`. The supported fields and defaults
are defined by `RewardCfg`, `ObsNoiseCfg`, `DomainRandRangesCfg` and
`RecoveryCfg`. Timing is fixed. The task fields `term_height` and `term_tilt`
are aliases for the corresponding reward fields. Specify each threshold once.

Custom checkpoints carry a top-level `mdp` object with integer `version: 1`
and the fields of each changed group. Omitted groups or fields inherit defaults,
including legacy thresholds from the flat checkpoint `config`. If both records
specify a threshold they must agree. Default checkpoints omit the extension.
Resume, weights initialization and evaluation restore these settings. Explicit
overrides must agree with the checkpoint. Weights initialization still starts
with fresh optimizers, replay, sampler state and training counters.
