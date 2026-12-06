# Learning ownership and compatibility

The ManagerBased CLI builds one ModelBasedRunner. The [Final Polish acceptance record](archive/results/2026-12-04-final-polish.md) covers the current CPU checks. The [rework verification report](archive/results/2026-12-04-learning-rework.md) describes the CPU coverage. The [earlier restructure report](archive/results/2026-12-03-learning-restructure.md) records the preceding implementation.

SuperMimicAlgorithm owns the models, optimizers, observation history and update counters. ModelBasedRunner owns iteration and fractional collection progress. ReplayBuffer owns the single ring storage and sampler caches; helpers receive references rather than copying storage. The environment remains owned by application composition, and the training adapter closes its native environment. RobotSpec and TaskLayout define identity, ordering and dimensions. Robot identity comes from the ordered contract; constructor defaults do not infer a robot.

| Canonical location under supermimic | Responsibility |
|---|---|
| learning/networks/normalization, mlp | Pure network operators and normalization |
| learning/networks/factory | Ordered model construction |
| learning/modules/{policy,critic,world_model} | Proprioceptive domain modules and model mathematics |
| learning/modules/perception | Optional perception/recurrent branch, isolated from the core path |
| learning/storage/{replay_buffer,schema,indexing,sampling} | Sole replay storage owner and sampling operations |
| learning/algorithms/supermimic | Orchestrate collection, replay sampling, model and normalizer modes, RNG, optimizer updates and counters |
| learning/algorithms/rollout | Assemble observation history, reference grids and critic frames |
| learning/algorithms/returns | Compute imagined returns and critic targets |
| learning/algorithms/diagnostics | Reduce world-model errors and compute diagnostics |
| learning/algorithms/supermimic_perception | Optional sensor conditioning, recurrent burn-in, decoder losses and generated-reference scopes |
| learning/runners/model_based_runner | Warmup, update order, healthcheck, log/save/evaluation cadence |
| learning/utils/logger | Pending metrics, distributed reductions and timed logging |
| learning/utils/checkpoint | Atomic snapshots, distributed RNG/samplers, validated full and weights-only restoration |
| learning/env/vec_env and envs/adapter | Typed observation and transition boundary and managed statistics |
| runtime/training | Bind the environment, services and checkpoint contract to one algorithm/runner |
| contracts/execution | Ordered identity and execution compatibility |
| envs/control_contract | Native controller snapshot outside the hot path |
| runtime/preparation, provenance | Input validation and source evidence, respectively |
| runtime/configuration | Resolve JSON and explicit CLI options, task/data/execution settings and RunnerCfg |
| cli/train | Argument parsing and runtime invocation |
| runtime/workflows | run_prepare/check/train/evaluate and resource ownership |

Supported application execution is proprioceptive ManagerBased training, recovery, restore, weight initialization and fixed trajectory evaluation. Historical recurrent/perception model mathematics and PMG/mixed replay helpers remain for compatibility and mathematical tests, not native deployment: camera, motion_sharding and rollout_archive implementations are absent. Unsupported selectable CLI combinations and perception checkpoint restoration fail before simulation starts. Historical flat configuration is decoded only by migrations.py into CheckpointPayload with typed RunnerCfg/settings. Production model/optimizer assembly reads those objects; the old Trainer forwarding constructor is removed.

### Configuration and checkpoints

`runtime.configuration.resolve_run` resolves TaskCfg (robot, joints and controller), DataCfg (asset and motion paths), ExecutionCfg (backend and execution choices), and RunnerCfg (learning and schedule). For fresh runs, the CLI applies the architecture preset, sectioned JSON and explicit arguments in that order. Historical algorithm spellings such as `wm_batch` bind to their typed field. The small preset uses two 64-wide layers in the actor and world model and keeps the critic widths at 256 and 128. Fresh Newton enables velocity limits by default. An older Newton checkpoint that omits the field restores with the limits disabled.

Example JSON fragment for a new run:

```json
{
  "actor": {"hidden_dims": [128, 64], "activation": "elu", "use_relative_orientation": true},
  "algorithm": {"optim": {"actor_betas": [0.9, 0.95], "max_grad_norm": 0.5}},
  "replay": {"buffer_steps": 512, "warmup_steps": 64}
}
```

`Checkpointer.load` invokes `learning.utils.migrations` once to decode ordered historical records and preserve unknown fields. The default checkpoint retains its outer keys and flat configuration. Nondefault settings that the flat configuration cannot represent are written under `learning.version = 1`. Loading supports the earlier unversioned actor action limit. Source-data and normalized-input evaluation preflights construct the saved policy on CPU. Generic evaluation, full resume and weights-only import check the same saved settings. Explicitly changed runner schedule or location fields can be added to a sparse checkpoint.

The actor section owns `use_relative_orientation`. The flat checkpoint field
`actor_relative_orientation` and the legacy algorithm alias resolve to that
field. Conflicting checkpoint records are rejected. Both algorithms read
the configured policy's orientation input width.

### Policy inference

`Policy.act_inference(obs_hist, goal, *, state=None, reference=None,
perception=None, relative_orientation=None)` runs one forward pass without
gradients and clips finite commands to the configured action limit. With
orientation feedback enabled, pass the six-dimensional feedback explicitly or
supply the current state and reference batch so the policy can derive feedback
from `state[1]` and `reference.now.R` in the actual base frame. Optional
perception tensors are forwarded to a policy that supports them.

The shared evaluation rollout uses this method when available, fails on
nonfinite commands in active rows, and masks completed rows. Plain callable
policies remain supported. The public `evaluation.policy_action` retains its
raw forward and gradient behavior.

Policy.forward maps normalized goal and proprioceptive history to an action. Collection and imagination apply their own exploration noise and action bounds around the shared forward call. This preserves optional sensor hooks and the historical RNG sequence.

The public learning package exports models, configuration, storage, services and the runner. ModelBasedRunner receives the algorithm and services explicitly. Collection and updates belong to its algorithm; weight import belongs to its checkpointer. The native train and evaluation paths share the policy action limit. Legacy checkpoints default to 20. A nondefault limit is saved in the optional learning section and restored for both training and inference.

Resume restores optimizer/normalizer/counters/RNG and refills Replay; it does not restore the full simulator. init_weights starts fresh optimizer/counters/RNG. Robot order and execution semantics are compatibility constraints; content provenance is recorded separately, not treated as blanket incompatibility.

Use installed supermimic train for prepare/check/train/evaluate and resume/init-weights. supermimic eval-job runs complete trajectories; G1 is the all40 preset. See [robot onboarding](robot-onboarding.md). Retired scripts/config/trainer aliases are not supported runtime interfaces.

Frozen comparisons use git archive on the pinned baseline commit. They require that commit in local Git history. CI fetches history. Source tests run with python -m pytest -q tests/unit tests/robots; SUPERMIMIC_CUDA_PARITY=1 opts into the same full-cycle fixture on CUDA. Native tests remain separate. The deterministic transition fixture is a learning test, not a substitute for native physics.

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

Training samples friction from `friction`, calibration symmetrically within
`calibration_scale`, and COM offsets from the three ordered `com_ranges`
intervals (x, y, z). The independent `com_scale` remains the COM normalization
divisor. Newton and PhysX ground setup uses the training friction lower bound.
Evaluation retains the historical material settings and deterministic episode
context. Custom ranges are also used for the learner's context normalization.

### Observation hooks

Runner observers receive refill, collection, iteration, metrics and train-end events at existing lifecycle boundaries. Optional algorithm observers report gradient norms after the unchanged finite gradient clipping and imagined history after original reconstruction/noise. Profiling installs these observers explicitly, without method replacement or synthetic completion exceptions. Observer-on/off full-cycle equality covers snapshots, metrics, gradients and RNG.
