# Supported execution and limits

SuperMimic supports proprioceptive motion tracking and recovery through Isaac Lab ManagerBased, one SuperMimicAlgorithm, one ModelBasedRunner, one ReplayBuffer and shared FK/evaluation infrastructure. Different robot presets train separate policies.

| Preset | Supported use | Boundary |
|---|---|---|
| G1 | Native tracking/recovery, prepare/check/train, resume/weight initialization, both goals, strict/full_clean on all 40 prepared LAFAN1 clips | Experiment-specific policy quality and convergence require their own evidence |
| synthetic | Public five-state/four-action fixture; prepare, native control/FK/observations, bounded training/resume and both evaluation protocols | Integration example, not a physical robot or locomotion policy |
| RX-P2 | Registered ordered description and private asset/control diagnostics through shared ManagerBased | Company assets remain private; matching real motions unavailable, so real-motion training/resume/tracking evaluation is unverified |

New robots provide RobotSpec, an asset factory, necessary data adaptation and a task preset. They do not add robot-name branches to the shared learner, storage or rollout. See [robot onboarding](robot-onboarding.md).

## Interfaces and compatibility

Use installed supermimic commands or python -m supermimic. One Gym task, SuperMimic-Tracking-v0, accepts robot/task configuration. Canonical packages are listed in [repository layout](repository-layout.md).

Checkpointer.load is the single ingress for supported plain-data checkpoint migrations. Ordered state/action/goal/body identity, task/model dimensions and execution/control semantics determine compatibility. Controller checkpoint_identity and migration mappings are retained. Resume restores training state and refills replay; init_weights starts fresh optimizer/counters. Arbitrary object pickles from external modules are not a supported compatibility promise.

Grouped actuator execution is the production path and retains independent joint delays. Reference/lean/bounded recomputation and FK options retain their documented defaults; batched FK is evaluation/explicit-profile functionality. Gradient finite checks remain enabled. Fresh Newton uses the [versioned velocity policy](newton-velocity-limits.md); restoration preserves saved physics, including disabled limits when the saved setting is absent.

## Optional and unverified functionality

Optional perception/recurrent model mathematics and serialization helpers remain available to mathematical tests. Native deployment of camera, motion_sharding and rollout_archive is not shipped. Unsupported selectable CLI combinations are rejected by preflight before simulation. The optional archive_sink Python interface depends on a recorder that is not supplied in the public package; it is not a supported deployment interface. Shape/unit tests do not establish native support.

Heterogeneous robot batches, shared cross-robot policies, passive-joint control, TN, additional physics backends, perception deployment, DDP and data retargeting are outside this delivery. More-than-29, continuous/fixed-joint contract/FK tests do not establish an additional real robot's native policy.

Newton and PhysX diagnostics do not establish physical equivalence. A short training window proves bounded health only. Full-clean endpoint coverage does not prove tracking success, and a completed experiment alone does not prove convergence or stable performance gains.

## Acceptance and evidence

Source CI runs Ruff, repository hygiene, source tests and an isolated staged-wheel installation. CUDA numerical/gradient/optimizer/RNG parity and native GPU integration require the pinned runtime and explicit private resources; missing-resource skips are not acceptance. Checkpoint compatibility additionally requires preflight and bounded restoration of the declared real checkpoint.

Current code and commands are described in the top-level documents. Revision-specific plans, counts, machine details and experiment outcomes live in [docs/archive](archive/README.md); those records validate their own revision and never substitute for final-tree checks. Private resources, full logs and weights remain outside Git.
