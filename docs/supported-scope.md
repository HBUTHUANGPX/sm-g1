# Supported execution and retained compatibility

The supported real-robot morphology is G1 through the original ManagerBased
environment and Trainer, with proprioception and all 40 LAFAN1 clips. Existing
G1 learning algorithm, recovery settings and execution defaults remain unchanged.
Commands use the installed `supermimic` CLI. Checkpoints retain their format and add ordered execution/control
metadata; see [robot onboarding](robot-onboarding.md).

## Retired incomplete environment

`SuperMimic-ERP-RXP2-v0` and `envs/perception.py` are removed from the public
release. Its required `erp` and `geometry` implementations were not distributed,
so registration did not make it runnable. The historical source and method
fingerprints remain available at commit `53e214ebb32d31e10cfb7f36f4e4dc7e3141c410`;
the historical contract manifest recorded retired fingerprints separately before the AST safeguard was superseded. This is an
intentional retirement of an unsupported environment, not a replacement of the
original ManagerBased lifecycle.

## Retained interfaces

- Historical script wrappers and the `env_managed` import are retired. Use
  `supermimic train/evaluate/eval-job/experiment/profile/release/assets` and canonical
  imports under `supermimic`.
- RX-P2 uses the registered preset plus shared tracking configuration; its presence
  does not claim a runnable public RX-P2 asset bundle.
- `RobotKinematics` preserves the original URDF kinematics mathematics; G1/RX-P2
  descriptions supply their own ordered contracts.
- Perception configuration fields and shared model/trainer helpers remain to
  preserve serialization and imports. G1 entry points enforce proprioception.
- Grouped actuators are the only production actuator execution. Reference/lean/bounded FK and recomputation retain existing defaults; batched FK is supported for evaluation/explicit profiling, not standard training.

## Unsupported optional branches

The public tree does not ship `camera`, `motion_sharding` or `rollout_archive`.
Consequently recurrent perception, `MotionLib.from_yaml(sharding="group")`, and
`evaluate_tracking(archive_sink=...)` are not supported deployment features.
The normal 40-clip G1 loader and fixed strict/full_clean workflow do not select
these branches. CPU tests of import-path spelling do not validate those features.
No missing private implementation is imported into the public repository.

## Module ownership

Independent joint delay primitives live in `envs/actuators/joint_delay.py`, shared by
training and evaluation. The previous `evaluation.joint_delay` forwarding location is retired. Native actuator batching remains in
`envs/actuators/grouped_actuators.py`; the evaluation wrapper retains its evaluation guard.

## TrackingSim retirement

The non-ManagerBased `TrackingSim` implementation (`envs/legacy.py`) and its
`env.py` alias are retired. Neither is referenced by the current production
training/evaluation paths. This deliberately removes those two historical import
paths; it does not replace them with a misleading alias to a different API.
Source and fingerprints are retained at `4db3dfc5be379c256def9e3098fd11a6305e6797`
and in the historical manifest's retired-contract section. Historical experiments can use
that revision. `env_managed.py`, obsolete G1 config/trainer forwarding modules,
the old module map and script wrappers are retired.

## Canonical Python imports

Use `supermimic.envs.core.manager_based`, `supermimic.envs.configs.tracking`,
`supermimic.learning.runners`, `supermimic.robots` and the other owning packages.
Checkpoint loading uses `Checkpointer.load`; historical plain-data formats and
controller identities are migrated once in `learning/utils/migrations.py`.
Supported checkpoints store tensor state dictionaries and plain configuration.
Arbitrary external pickles of retired module objects are not promised compatible.

## Native integration support (updated 2026-12-03)

| Preset | Evidence | Limit |
|---|---|---|
| G1 | Existing native ManagerBased, both goals, delay/collision checks, all40 strict/full_clean regression | New from-scratch 6600 run and both full-40 profiles complete; historical same-checkpoint regression remains unavailable |
| synthetic | Public five-state/four-action native asset; preparation, FK/observations/actions, short train, resume, both goals/profiles, grouped recovery | Procedural integration fixture; no physical robot or convergence claim |
| RX-P2 | Private no-head asset/control diagnostics through original ManagerBased; see current physics report | No public company asset bundle; real motion training/resume/evaluation missing; physical equivalence is not established |

Adding a preset requires a description, asset factory, necessary data adapter
and task preset, not changes to shared training algorithms. Different robots
train separate policies. Generic evaluation derives its clip count from the
validated catalog and shares the G1 rollout/report lifecycle.

Not implemented or not established: heterogeneous robots in one batch, a shared
cross-robot policy, passive-joint control, TN, new simulator backends, perception,
DDP, formal convergence, or stable performance gains. More-than-29-joint and
continuous/fixed-joint coverage is contract/FK testing, not an additional native
robot acceptance. See [phase-two evidence](archive/results/2026-12-02-engineering.md).

### Resource status clarification (2026-12-03)

The executing environment has now received and hash-verified the private RX-P2
configuration snapshot and 28 meshes. The no-head geometry payload is restored
in an independent copy; original USD/URDF inertia differs. The versioned shared Newton limiter has
bounded native evidence without changing those original inputs. Controlled Newton/PhysX diagnostics
passed bounded checks; matching real motion data is still unavailable. See the
[current asset/control/physics evidence](archive/results/2026-12-03-rxp2-physics.md). The older home-machine G1 checkpoint has a known historical Windows origin but no currently accessible file/path. The separate completed new server6600 checkpoint is available and used by the current engineering compatibility gate. This is a receipt and
verification gap, not a claim that the original files do not exist. See the
[exact input and acceptance requirements](archive/results/2026-12-03-acceptance-followup.md).

## Shared Newton velocity limits

Fresh G1, synthetic and private RobotSpec-based Newton tasks use the versioned pre-integration velocity policy. Original inertia, PD, position limits and collision settings remain unchanged. Supported integration modes, legacy restore behavior and limits of the PhysX comparison are documented in [Newton velocity limits](newton-velocity-limits.md). RX-P2 real-motion training and policy evaluation remain unverified without matching motion data.

## Final engineering acceptance

The final closure is infrastructure and contract acceptance, not policy-quality or cross-backend equivalence acceptance. The completed new G1 experiment is documented in [6600 results](archive/results/2026-12-03-g1-6600-final.md); it is not the historical Windows checkpoint comparison. RX-P2's missing matching real motions do not block this infrastructure delivery. The [final checklist](archive/results/2026-12-03-final-acceptance.md) distinguishes checks rerun on the deliverable from earlier experiment evidence.

The four-PR packaging/ownership finalization is tracked by [current engineering acceptance](engineering-acceptance.md). Historical evidence is archived and does not substitute for final-tree tests.
