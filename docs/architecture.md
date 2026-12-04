# ManagerBased multi-robot source architecture

The active implementation retains the Isaac Lab extension namespace
`mimic_baseline.tasks.supermimic`. All paths below are relative to
`mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/`.
This reorganization preserves the original ManagerBased lifecycle, learning
methods, network sizes, checkpoint keys and recovery semantics. It introduces
no new simulator abstraction or learning backend.

| Directory | Responsibility |
|---|---|
| `contracts/` | Ordered morphology, task selections and tensor layouts |
| `core/` | Analytic MDP, rotations, action bounds, recovery math and base kinematics |
| `data/` | LAFAN1 conversion, motion loading, reference providers and sampling |
| `robots/g1/`, `robots/rxp2/` | Robot metadata, kinematics and asset configuration |
| `envs/configs/` | Base and G1 ManagerBased configurations |
| `envs/mdp/` | Native action, command, event, observation, reward and termination terms |
| `envs/managers.py` | Transition capture and four-group probabilistic termination |
| `envs/manager_based.py` | Original environment lifecycle and reset behavior |
| `envs/adapter.py` | Managed observations and transitions consumed by the model-based algorithm |
| `envs/actuators.py`, `randomization.py` | Delay buffers and physical randomization |
| `envs/simulation.py` | Shared simulation construction defaults |
| `learning/` | ModelBasedRunner, algorithms, networks, replay, typed configuration and checkpoint services |
| `evaluation/` | Rollout execution, tracking metrics and report serialization |
| `runtime/` | Configuration restoration, runtime checks and release paths |
| `cli/` | Argument parsing and application composition |
| `validation/` | Contract-driven native checks plus retained G1-specific assertions |

The model-based runner schedules collection, updates, logging, evaluation and checkpoints.
Its SuperMimicAlgorithm owns the networks, optimizers, observation history and update counts.
ReplayBuffer owns the ring and sampling caches. Runtime composition supplies the managed
environment, ordered robot contract and checkpoint validation callbacks. The original
Trainer constructor builds these owners for existing callers. The learning API imports on CPU.

Dependency direction is CLI → runtime composition → environment/learning/data →
core math. Simulator APIs belong to robot assets and environment modules. Keep
`core`, data math and model construction importable without Isaac Lab. The
package initializer only registers explicit Gym entry points. The incomplete ERP environment has been retired from the public tree. Shared
learning configuration and optional perception math remain for compatibility;
see [supported scope](supported-scope.md).
The old `TrackingSim` implementation and its `env` import are retired and retained
in Git history at `4db3dfc`; the standalone `supermimic_g1/` remains in Git history
at `4727620`. ManagerBased G1 does not delegate its physics loop to either.

## Commands and compatibility

Use root entry points from the repository or exported release:

```bash
python scripts/train_g1.py --help
python scripts/evaluate_g1.py --help
python scripts/run_g1_experiment.py --help
python scripts/export_g1_release.py --help
```

The previous `mimic_baseline/scripts/supermimic/` command paths remain wrappers.
Only the explicitly supported `env_managed` import remains as a root alias.
Other historical leaf imports and the root `mdp/` forwarding directory have
been retired; import canonical modules under `core`, `data`, `learning`, `robots`,
`envs`, `runtime` and `validation`. `.github/g1-module-map.json` is a historical
migration map from previous module paths to canonical import targets. Evaluation remains a package with its established exports.

Checkpoint format remains `supermimic-g1-v1`. No state-dict key migration is
required. Configuration restoration still rejects incompatible architecture and
physics overrides. Resume refills replay using the original behavior; it is not a
bitwise continuation of saved simulator state.

## All-40 evaluation

```bash
python scripts/evaluate_g1.py --checkpoint runs/train/model_3000.pt --data-root data/g1 --output runs/eval-3000 --dry-run
python scripts/evaluate_g1.py --checkpoint runs/train/model_3000.pt --data-root data/g1 --output runs/eval-3000
```

Use a **new output directory**. Preflight checks all 40 finite 36-column source
CSVs, nonzero quaternions, required asset files, supported saved configuration,
finite policy tensors and strict CPU policy loading. It does not validate USD
references or prove GPU runtime compatibility; those require actual simulation.
Dry-run creates no output directory and launches no simulator.

The command infers backend/model configuration from the checkpoint. It evaluates
from each clip's first frame to its original unpadded endpoint. Observation/reset
noise and physical randomization are disabled; actuator delay follows the saved
configuration and seeded reset behavior. Tracking failure termination is
deterministic, with no training recovery protection period. Version 2 corrects the original endpoint boundary; see the [two evaluation profiles](evaluation-profiles.md) for clean full-trajectory evaluation and historical comparability limits.

Outputs: `evaluation_manifest.json`, `evaluation.log`, `perclip.json`,
`perclip.csv`, `by_category.csv`, and `summary.json` containing checkpoint SHA256,
iteration, all-40 coverage, completion count and failed clip names. A failed
execution/validation produces `failure.json` and no success summary. Completion
of the command does not imply that the policy completed the motions.

## Validation and release discipline

CPU suite:

```bash
uv run --with torch --with pytest --with numpy --with pyyaml --with gymnasium python -m pytest mimic_baseline/tests/g1 -q
python .github/check_repository.py
```

Architecture tests check canonical imports, registration and compatibility paths.
Numerical regression tests compare model initialization, bounded training
cycles, optimizer state and RNG against an isolated frozen Git revision. These
CPU tests use tensor transitions. CLI/import checks use the real package initializer.

Exports consume only the committed publication allowlist and record file SHA256s.
Keep every running experiment's exported source immutable until its automatic
evaluation finishes. Deploy architecture validation to a separate directory;
compare evaluation on the same checkpoint and verify full-network train/resume
before treating the reorganization as runtime-validated. Never copy generated
assets, datasets, checkpoints or machine connection details into Git.

## Runtime acceptance (2026-11-07)

Validated exported source `ce85602d96c237aaa9e21c4e8551a790833f8197` on the
existing Windows Newton runtime; all 139 exported file hashes matched. Later
commits record results and documentation only. See [machine-readable evidence](results/2026-11-07-g1-architecture.json).

- Mac CPU: 45 passed. Windows CPU: 44 passed, one Git-only export test skipped
  because Git is absent there; export was tested on Mac/CI. GPU regression: 5 passed.
- The original function/configuration check reported 393 unchanged contracts and two documented evaluation-only exceptions at that revision. Frozen numerical regressions now supersede the historical AST fingerprint checker.
- Newton recovery environment: 64 environments, 205 finite steps; delay ticks
  0–4, upside-down resets, collision clearance, self-contact, probabilistic groups,
  protection boundary, evaluation termination and partial reset checks passed.
- Full original networks, 32-step BPTT: train to iteration 2, resume to 4; a
  pre-refactor checkpoint resumed from 12 to 14. All three optimizer counters
  and finite parameters were verified. These are execution tests, not convergence.
- Same model_3000 checkpoint and all 40 clips evaluated with both source versions.

| Evaluation | Completed clips | Mean normalized return |
|---|---:|---:|
| Original automatic run | 0/40 | 0.06922115 |
| Original unchanged-source repeat | 0/40 | 0.06601041 |
| Reorganized source | 0/40 | 0.07272094 |

**Numerical reproducibility limit:** the unchanged old version itself changed
termination steps on six clips, by up to 3036 steps. Old versus reorganized
source changed four clips, by up to 3169 steps. Thus these results do not establish
bitwise trajectory parity or statistical equivalence; three evaluations are not
a performance comparison. No success outcome changed, and no improvement is
claimed. The original-source contracts guarded numerical/manager method bodies
and configuration classes during that migration. That migration did not alter physics
settings to force repeatability. No physical robot was tested.

## Multi-robot contracts

The same ManagerBased managers, ModelBasedRunner, ReplayBuffer, networks and FK execution
paths serve every registered preset. Robot names are resolved at composition
time in `robots/registry.py`.

- `RobotSpec` records immutable, ordered state joints, policy-controlled joints,
  root/tracked bodies, explicit fixed-servo targets and optional recovery roles.
- `TrackingTaskSpec` selects goal joints and tracked bodies independently of
  morphology. `TaskLayout` derives state, observation, goal, xi and critic widths.
  State order, action order, goal order, motion-file order and simulator order are
  separate contracts; equal dimensions do not establish compatibility.
- MotionLib binds named source coordinates into canonical state order. Missing
  coordinates require explicit fixed-servo values. Original clip endpoints are
  retained separately from training padding and resampling.
- URDFKinematics and its batched/lean/bounded implementations share topology.
  Revolute joints require finite ordered limits; continuous joints have no
  position-limit penalty. Fixed URDF joints do not create state coordinates.
- ManagerBased resolves named simulator bindings once. Every non-policy state
  coordinate must currently have an explicit fixed-servo target; passive native
  control is rejected. An injected MDP must match its catalog's ordered contract.

For a new robot, implement a specification factory and native asset factory,
register a `RobotPreset`, provide normalized named NPZ/YAML motion plus URDF/USD
assets, and select a tracking task. The asset factory supplies action-order
scales. An optional data factory supports a robot-specific source adapter. Keep
robot-specific names and calibration in presets.

`scripts/train_g1.py` retains its historical filename and default G1/LAFAN1
behavior. It also accepts `--robot`, `--motion-file`, `--robot-urdf`,
`--robot-usd`, `--goal-joints` and `--tracked-bodies`. The fixed
`scripts/run_g1_evaluation.py` remains the G1/LAFAN1 all-40 preset.
`scripts/supermimic.py` delegates the same training CLI; its `evaluation-job`
subcommand reuses the existing full-trajectory workflow for any validated catalog.

New checkpoints retain existing model parameter keys and save an ordered
`robot_contract`. Resume rejects reordered or incompatible same-width contracts;
legacy G1/RX-P2 checkpoints use explicit historical schemas. The saved goal mode
is passed to both environment observations and evaluation. Historical constructor
defaults are compatibility adapters, not robot-identity inference.

Supported morphology is a floating-base tree with revolute, continuous and fixed
URDF joints. Humanoid recovery requires the declared recovery bodies; tasks
without recovery may select smaller body sets. No new backend, perception, TN,
passive-joint controller or cross-robot shared policy is introduced. Synthetic
fixtures test both smaller and larger state dimensions, non-prefix actions and
permutations; they do not establish training quality for a second physical robot.
See the [final validation report](results/2026-12-02-multi-robot.md).

## Native preset integration and execution identity

The [robot-neutral onboarding guide](robot-onboarding.md) provides executable
prepare/train/resume/initialization/evaluation commands and the complete public
five-joint example. JSON configuration separates robot, data, task, algorithm,
execution and evaluation responsibilities without a new framework.

Checkpoints extend the ordered contract with task/control semantics and retain
model state dictionaries and optimizer parameter ordering. Input/code digests are
provenance rather than unconditional incompatibilities. Evaluation snapshots
input identity before and after the shared rollout and across both profiles;
changed data/assets fail the job. Full_clean explicitly transforms delay only.

Common native validation lives in `validation/native.py`; G1 wrappers preserve
its armature and self-contact assertions. The native synthetic test invokes real
CLI preparation, ManagerBased training, restore and evaluation subprocesses.
See [the engineering acceptance record](results/2026-12-02-engineering.md).

## Newton integration velocity policy

The shared TrackingEnvCfg selects the project-local pre-integration limiter for fresh Newton jobs. Robot descriptions supply the velocity bounds. Full restores preserve historical physics. See [configuration and compatibility](newton-velocity-limits.md).

## Final Polish boundaries

The original ManagerBased environment and one model-based runner still compose
the task. The actor owns relative-orientation configuration, evaluation shares
policy inference, and the learner uses extracted rollout, return and diagnostic
operations while retaining update and RNG ownership. The versioned MDP settings
restore through the same runtime configuration for training and evaluation.
See [learning ownership and compatibility](learning-architecture.md) and the
[Final Polish acceptance record](results/2026-12-04-final-polish.md).

### Actuator execution

ManagerBased initialization batches compatible single-joint delayed-PD asset
descriptions before creating the native scene. Training, checking and evaluation
share this path; no production reference actuator execution branch remains.
Asset factories may still describe each joint independently. Implicit control
continues to use the native backend executor.

The grouped delay tensor retains one lag per environment and joint. Reset draws
in asset insertion order preserve the historical RNG sequence; simulation steps
compute PD and all delay channels in batches. Zero-time reset writes do not tick
history. Reference/lean/bounded FK and activation recomputation remain separate
choices. Old checkpoints restore with the same control parameters; explicit
reference actuator execution options must be removed from old launch commands.
