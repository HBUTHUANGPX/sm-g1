# ManagerBased multi-robot architecture

The installed `supermimic` package composes the Isaac Lab ManagerBased lifecycle, tracking mathematics and model-based learning. Each robot supplies ordered metadata, assets, optional source adaptation and a task preset. One environment, algorithm, runner, replay owner and evaluator serve these presets.

The package registers one Gymnasium task, `SuperMimic-Tracking-v0`. After
launching the simulator, callers pass a resolved `cfg`, or `robot` and a
`recipe` dictionary of environment configuration fields. Robot identity
conflicts fail before environment construction. The base environment defaults to the public synthetic preset. An omitted controller is resolved by the selected RobotPreset; explicit controller settings remain unchanged. Evaluation uses the same
entry with its evaluation configuration. The runtime workflow owns launch/close and passes
its resolved configuration through this registration.

| Location under src/supermimic | Owner |
|---|---|
| contracts/robot.py, layouts.py, execution.py | Ordered identity, state/action/goal/body selections, shapes and execution compatibility |
| math/ | Simulator-free rotations and generic FK |
| tasks/tracking/ | Tracking configuration, analytic MDP and recovery mathematics |
| data/motion.py | MotionParser catalog/metadata parsing and MotionLib tensor loading/padding |
| data/reference.py, sampling.py, converters/ | Reference providers, sampling and explicit source-format conversion |
| robots/preset.py, registry.py, g1/, rxp2/, synthetic/ | Lazy preset factories, morphology, assets, source catalogs and robot assertions |
| envs/configs/, mdp/, core/managers.py | Task composition, original native terms and transition/termination managers |
| envs/core/manager_based.py, adapter.py | Original environment lifecycle and pre-autoreset learning transitions |
| envs/actuators/ | PD/curve calculation, grouped execution and independent delay storage |
| envs/inspection/ | Effective native control snapshot and installed check workflow |
| envs/physics/ | Native solver advance, velocity caps, randomization and collision geometry |
| learning/ | One ModelBasedRunner, SuperMimicAlgorithm, model/optimizer owners, ReplayBuffer and services |
| evaluation/profiles.py, rollout.py | Protocol definitions and one vectorized full-trajectory rollout |
| evaluation/metrics.py, reporting.py | Ordered reductions, protocol validation, JSON/CSV/Markdown reports |
| runtime/ | Resolve typed configuration, prepare inputs, assemble execution and retain provenance |
| cli/ | Argument parsing and command routing; profile/release in cli/dev/ |
| assets/ | Parameterized download and URDF/MJCF/USD conversion |

Dependencies flow from CLI through runtime composition to environment, learning and data, then to contracts, math and tracking tasks. Task mathematics receive native collision services through explicit injection. Generic math, data parsing, networks and CPU CLI preflight do not import the simulator. Native assets/environment modules load Isaac Lab when needed. Production code never imports tests. Operational diagnostics stay installed because `train --mode check` consumes them; test/benchmark fixtures live in `tests/helpers`.

ModelBasedRunner owns iteration and fractional collection progress. SuperMimicAlgorithm owns models, optimizers, history and update counters. ReplayBuffer owns one ring and its sampler caches. Helpers operate on those owners rather than creating parallel storage or training implementations. See [learning ownership](learning-architecture.md).

## Lifecycle observation and profiling

Runner observers receive refill start/end, iteration start/end, collection, metrics and train-end events. Algorithm diagnostic observation points expose original gradient norms and imagined history after their existing calculations. No observer replaces collect/set_lr/update methods, draws RNG or changes gradient clipping. Default execution has no installed diagnostic observer.

The profiler uses these explicit boundaries and the same Trainer. Ten iterations/five warmup/`--no-cprofile` is the bounded timing protocol; final logging/checkpoint I/O remains included. Evaluation profiling passes a step bound to the same rollout and never writes full-evaluation success reports. Optional state-cache verification compares actual cached/native observations and costs extra reads/synchronization.

## Contracts and restoration

RobotSpec/TaskLayout bind state, action, goal and body order once; native steps use cached indices and batched tensors. Equal dimensions with different names/order are incompatible. Fixed servo targets are active controls, not passive joints. State joints, source joints and simulator traversal order need not match.

`Checkpointer.load` is the single historical migration ingress. `learning/utils/migrations.py` converts old controller names/configuration/RNG layouts into a normalized archive with typed RunnerCfg/settings. Training and evaluation reuse that archive.

Resume restores model/normalizer/optimizer/counters/RNG and refills replay; it does not reproduce saved simulator/replay state bit for bit. Weight initialization starts fresh training state. Robot/task/model/control semantics are compatibility constraints. Asset/data/converter/code digests record provenance; every byte change is not automatically incompatible. Missing historical Newton velocity-limit settings restore false. See [onboarding](robot-onboarding.md) and [velocity policy](newton-velocity-limits.md).

## Runtime services

runtime/workflows.py owns ManagerBased composition and train/check/prepare/evaluate resource lifetimes. runtime/evaluation.py owns shared preflight, complete-trajectory evaluation, reproducible jobs and post-run queues; runtime/experiments.py owns pinned experiment orchestration and release verification. Runtime services do not import CLI modules.

## Evaluation and evidence

`supermimic evaluate` performs CPU preflight, then uses the common rollout/report pipeline. `eval-job` adds checkpoint selection, isolated profiles, status/progress and combined report validation. Clip counts and original endpoints come from the selected catalog; G1 remains the all-40 preset. Strict and full_clean keep their existing semantics. Missing/failed artifacts cannot produce a successful job.

Source gates compare complete fixed-seed numerical, gradient, optimizer and RNG behavior against frozen Git revision `d2ce05cc5ed74855d44fc376650bab6a19636b73`. That revision must remain available locally. Real native gates additionally cover delay, selective reset, FK/observations, non-prefix actions, fixed servo, both goals and bounded train/resume/evaluation.

See [supported scope](supported-scope.md). Revision-specific evidence belongs in [the archive](archive/README.md).

## Parameter ownership

Tracking timing, observation noise, recovery and evaluation physics live in tasks/tracking/configuration.py. ResetNoiseCfg is attached to the motion command configuration; native config resolution copies it per instance. SimulationCfg derives dt from DEFAULT_TIMING_CFG. The explicit ground asset path is scene.ground.spawn.usd_path, with the environment ground_usd override applied during composition. Scalar asset-path fields must not be added to InteractiveSceneCfg because its collector treats extra fields as assets.

MotionLib accepts bin_frames, fk_chunk_frames and goal_joint_vel_scale; references and mastery sampling consume the catalog settings. StandingPushCfg owns standing/push protocol thresholds. learning/config/perception.py owns optional sensor geometry and conditioning configuration. These owners separate settings from tensor operators without adding a second configuration framework.
