# Adding and running a robot

The supported path is the original ManagerBased environment, its managers,
ReplayBuffer, SuperMimicAlgorithm and ModelBasedRunner. Each robot trains its own policy. Start with
[the Linux cu128 environment](linux-cuda128.md) and the
[verified fresh-install record](archive/results/2026-12-02-engineering.md).
Use a private persistent workspace for all generated files.

## Public native example

The synthetic preset uses primitive geometry and deterministic motions generated
by `robots/synthetic.py`; it contains no company assets. It is an integration
fixture, not a validated physical robot or a learned locomotion policy.
Set `WORKSPACE` to your private persistent directory and `DATA` to a directory
containing the existing prepared `ground/default_ground_plane.usda` and its
referenced material files (the normal G1 preparation supplies these assets).
The example writes its own assets and two motions under `$DATA/synthetic`.

Run from the repository with the verified environment activated:

```bash
python -m pip install --no-build-isolation --no-deps -e .
export DATA="$WORKSPACE/data"
supermimic train --robot synthetic --mode prepare --data-root "$DATA" --log-dir "$WORKSPACE/prepare"
supermimic train --robot synthetic --mode check --backend newton --no-recovery --num-envs 4 --data-root "$DATA" --log-dir "$WORKSPACE/check"
supermimic train --config docs/examples/synthetic-task.json --mode train --data-root "$DATA" --log-dir "$WORKSPACE/train"
supermimic train --robot synthetic --mode train --resume "$WORKSPACE/train/model_2.pt" --iterations 3 --data-root "$DATA" --log-dir "$WORKSPACE/resume"
supermimic train --config docs/examples/synthetic-task.json --mode train --init-weights "$WORKSPACE/train/model_2.pt" --iterations 1 --data-root "$DATA" --log-dir "$WORKSPACE/initialized"
```

Use new output directories. The training preset uses four environments, small
networks, buffer32/warmup16 and two iterations. Warmup4 is insufficient for the
existing world-model sampling window. This preset deliberately differs from the
unchanged G1 production training configuration. `--goal-mode state_relative`
selects the other supported goal representation.

To validate existing normalized data without claiming conversion:

```bash
supermimic train --robot synthetic --mode prepare --data-root "$DATA" \
  --motion-file "$DATA/synthetic/motions.yaml" \
  --robot-urdf "$DATA/synthetic/synthetic_five.urdf" \
  --robot-usd "$DATA/synthetic/usd/synthetic_five/synthetic_five.usda" \
  --log-dir "$WORKSPACE/validate"
```

Explicit preparation reports `operation: validated`, `converted_clips: 0`.
Missing/empty/malformed/incompatible catalogs fail. Adapter preparation reports
conversion separately. CPU preflight does not prove that USD dependencies can
be loaded; the native check is required.

## Complete-trajectory evaluation

Create a private `evaluation.local.json`, substituting absolute paths
(JSON does not expand shell variables):

```json
{
  "robot": "synthetic",
  "data_root": "/your/private/data",
  "motion_file": "/your/private/data/synthetic/motions.yaml",
  "robot_urdf": "/your/private/data/synthetic/synthetic_five.urdf",
  "robot_usd": "/your/private/data/synthetic/usd/synthetic_five/synthetic_five.usda",
  "checkpoint_root": "/your/private/resume",
  "output_root": "/your/private/evaluation"
}
```

```bash
supermimic eval-job --config "$WORKSPACE/evaluation.local.json" --execution grouped --scheduling sequential
```

This dispatches the existing evaluation job and rollout, including checkpoint
selection, both profiles, status/progress, metrics, report and failure handling.
The catalog determines the denominator: two clips here, with 50 and 75 original
transitions. `strict` retains native tracking-failure termination and saved delay;
`full_clean` disables failure termination and delay for diagnostic coverage.
Coverage is not tracking success. See [protocol details](evaluation-profiles.md).
The G1 preset uses the same installed eval-job command and retains all40 clips.
Never infer success merely from a completed process: inspect the job's validated
`status.json`, `summary.json` and `report.md`.

## Description, adapter and task responsibilities

Register a `RobotPreset` in `robots/registry.py` with lazy specification and asset
factories, plus a data factory when source conversion is needed. Follow the
complete implementation in `robots/synthetic.py`:

1. Return an immutable `RobotSpec` with ordered state/action joints, bodies,
   explicit servo targets and recovery roles.
2. Return the native `ArticulationCfg` and action-order scales from the asset
   factory. Supply valid URDF/USD and matching physics/control parameters.
3. Adapt the legal matching source motions to named NPZ/YAML. Do not manufacture
   a physical robot's motion correspondence from unrelated data.
4. Select goal joints, tracked bodies and recovery through task configuration.
   Use the generic native validation profile; retain specialized assertions in
   robot-specific profiles when needed.

Do not add robot-name branches to SuperMimicAlgorithm, ReplayBuffer or ManagerBased. Name binding
occurs at initialization; native execution uses cached indices and tensor
operations. A fixed position servo is actively held, not a passive joint.

| Contract | Synthetic order / value |
|---|---|
| State | br_joint, fl_joint, mast_joint, fr_joint, bl_joint |
| Action | fr_joint, br_joint, bl_joint, fl_joint (state indices 3,0,4,1) |
| Source data | mast_joint, bl_joint, fr_joint, fl_joint, br_joint |
| URDF | fl_joint, fr_joint, bl_joint, br_joint, mast_joint |
| Observed simulator | bl_joint, br_joint, fl_joint, fr_joint, mast_joint |
| Fixed servo | mast_joint = 0.2 rad |
| Default goals | Four action joints in action order: fr_joint, br_joint, bl_joint, fl_joint |
| Tracked bodies | br, root, mast, fl, bl, fr |
| Recovery roles | anchor=root; feet=bl,br; hands=fl,fr; required=mast |
| Control | 0.005 s physics, 0.02 s policy; joint-position PD targets |
| Action scale | 0.0625 rad per action unit; stiffness40, damping2 |

The authored MJCF order also differs from the simulator's resolved order; never
use an asset traversal order as the policy ABI.

## Configuration ownership

The existing JSON loader accepts the sections below plus typed actor/critic/world_model, optim/replay and mdp groups; explicit CLI arguments override
JSON values and unknown/misplaced keys fail:

| Section | Responsibility and examples |
|---|---|
| robot | preset, URDF/USD, actuator_type, max_delay |
| data | data_root, motion_file, clip_limit |
| task | goal_joint_names, tracked_body_names, recovery_enabled, goal_mode |
| algorithm | buffer_steps, warmup_steps, wm_batch, policy_batch, horizon |
| execution | backend, num_envs, iterations, resume/init_weights, log_dir, execution implementations |
| evaluation | evaluation_profile, evaluation_execution |

Source-format interpretation belongs to the selected data adapter. Explicit
`motion_file` accepts the existing normalized NPZ or YAML catalog schema.
The job configuration above owns checkpoint/output selection and scheduling;
it is intentionally separate from the training/task JSON. There is no second
configuration framework.

## Data, checkpoint and provenance contract

Normalized NPZ v1 declares matching `robot_name`, `joint_names`, `body_names`, `joint_pos`,
`joint_vel`, `body_pos_w`, `body_quat_w`, `body_lin_vel_w`,
`body_ang_vel_w`, and `fps`. Declare `schema_version=1`,
`quaternion_order="wxyz"` and
`coordinate_convention="world_z_up_x_forward_m_rad_s"` for new adapters.
Use metres, radians, seconds, world Z up/X forward. Body arrays are frame/body/
coordinate ordered; body names must include the declared root. The loader
validates shapes, finite values, names, quaternion norms and robot compatibility.
Legacy files may omit the new metadata and retain the documented wxyz convention;
unsupported explicit schema/coordinate conventions are rejected.

The synthetic source is 50 Hz. The G1 adapter resamples its 30 Hz source to 50 Hz.
Source sampling and conversion metadata are recorded separately. MotionLib
retains original endpoints before padding to training bins of 25 transitions;
padding repeats the final pose and zeroes velocities. Evaluation excludes that
padding. Preserve source hashes, converter version and frame conventions in a
new adapter, not just output dimensions.

Checkpoint `robot_contract` retains version1 and adds a versioned execution
contract. Ordered robot/action/goal/body identity, task layout, model loading,
control periods, action semantics, actuator parameters and recovery/goal settings
are compatibility checks. Same-width permutations are incompatible.
Legacy G1/RX-P2 checkpoints are accepted only through their explicit historical
schemas; older checkpoints cannot attest control metadata they never stored.

Asset/data/converter/code digests are provenance: a byte-level source change is
recorded, not automatically a model incompatibility. During one evaluation job,
however, input mutation is an error; input manifests must remain identical across
both profiles. The intentional full_clean delay override is explicit.

`--resume` restores saved configuration, models, optimizers, counters and
Torch/Python RNG; replay is refilled using the existing behavior. It is not a
bitwise continuation of simulator/replay state. `--init-weights` loads compatible
model weights into a new run with fresh optimizer/counters; it cannot be combined
with resume. Checkpoints are trusted local artifacts, not arbitrary downloads.

## Acceptance

```bash
python -m pytest -q tests/unit tests/robots
export SUPERMIMIC_NATIVE_DATA_ROOT="$DATA"
python -m pytest -q tests/gpu
```

GPU modules are marked by the root pytest collection policy. Set G1_TEST_URDF, G1_TEST_DATA_ROOT, G1_TEST_DEVICE=cuda:0 and SUPERMIMIC_NATIVE_DATA_ROOT to real prepared resources. Use SUPERMIMIC_CUDA_PARITY=1 for CUDA numerical/gradient/RNG checks in the source suite; missing-resource skips are not native acceptance.

The native suite actually invokes the original ManagerBased environment and learning entry point.
It checks two goal modes, preparation, native/analytic observations, action
scatter and servo, bounded train/resume, both evaluation profiles and grouped recovery. G1-specific delay, collisions and state-relative checks remain
in `tests/gpu`; generic validation does not remove them.
See the [support matrix](supported-scope.md) and
[actual results and limits](archive/results/2026-12-02-engineering.md).

For historical RX-P2 inputs and historical home-machine checkpoint receipt requirements, see the
[remaining acceptance audit](archive/results/2026-12-03-acceptance-followup.md).

The completed new server6600 checkpoint is used for current compatibility acceptance; it is not the unavailable historical home-machine checkpoint. See [current acceptance](engineering-acceptance.md).
