# Remaining acceptance audit — 2026-12-03

Baseline: merged PR19, main `11870cf18cd505f74550fb6d1123c97d9374e428`.
The existing authorized persistent workspace and `env.sh` are retained.
This follow-up does not repeat the accepted multi-robot refactor, native smoke
training, or performance experiments.

## Availability: local absence is not global absence

A scoped audit covered 12 accessible remote project/experiment roots and the
authorized local engineering tree. Cache/environment/submodule directories and
temporary pytest fixtures were excluded; unrelated users' directories and
unreachable computers were not scanned. The remote walk reported no traversal
errors. Its 96 checkpoint-like file records include duplicate experiment copies;
77 model/last checkpoint records were inspected through ZIP/pickle metadata
without deserialization. Their recorded iterations are 0,1,2,3,4,6,8,10,12.
No accessible mature G1 artifact was identified. File inventories and exact
machine paths remain private.

New handoff evidence supersedes any interpretation that original RX-P2
configuration files do not exist: five original configuration modules were
confirmed on the source Mac. The executing Ubuntu/DSW environment cannot
currently access those files. Complete URDF/USD/mesh assets, matching motions,
and transfer have **not** been verified. The user also identified the historical
6600 training host as the household Windows GPU machine; its current checkpoint
path/accessibility remains unverified. Neither statement proves receipt of an
artifact here. No remote computer was started and no formal training resumed.

## Minimum RX-P2 input package

Keep the entire package private, including source code and company assets.
Preserve relative paths and include a short manifest with source revision/date,
owner or authorized source, permitted local use, and file SHA256s.

| Required input | Exact interface or format | Minimum acceptance condition |
|---|---|---|
| Original configuration modules | Located files: `rx_p2.py`, `rx_p2_head.py`, `rx_p2_actuator_data.py`, `rx_p2_actuators.py`, `rx_p2_lattice.py`, plus their local import dependencies | Files received and dependency closure inspected; the five filenames alone do not prove a runnable bundle |
| Existing asset factory interface | `make_rx_p2_articulation_cfg`, `build_rx_p2_action_scale`, `NeckControlCfg`, `add_rx_p2_head` | Native asset configuration and action-order scales agree with the selected RobotSpec |
| Kinematics and physics assets | Headed floating-base URDF; matching USD/USDA/USDC root with referenced layers, meshes, textures and package-path mappings | All dependencies resolve locally; FK/native body transforms agree; collision/inertial/limit metadata available |
| Control calibration | Joint names/order, default pose, stiffness/damping, effort/velocity limits, armature, action scales, delay and neck servo targets | Plain position-PD semantics explicitly identified; no inferred calibration and no TN activation |
| Matching motions | Existing normalized NPZ v1 files and YAML catalog, or original matching source plus its adapter/configuration | Correct robot identity, names, units, frames, sampling and original trajectory endpoints; finite values and meaningful root motion |
| Task choices | Goal joints, tracked bodies, recovery setting and body roles | Choices bind successfully to RobotSpec and actual native bodies before training |

The public compatibility schema is `mondo_rx_p2`: 29 ordered state joints,
27 policy-controlled body joints and two neck servos. The authoritative ordered
lists are in
[`robots/rxp2/specification.py`](https://github.com/HBUTHUANGPX/sm-g1/blob/7d12c6bd802e0ad816082f6e01997be3e6a264f9/mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/robots/rxp2/specification.py).
The action order is the first 27 entries of that explicit list, not the simulator
traversal order. Default neck yaw/pitch targets are both 0 rad; other calibration
must be declared consistently in the private specification and asset factory.
Do not silently apply the historical perception neck tilt.

Root: `base_link`; recovery anchor: `waist_pitch_link`; feet:
`l_ankle_roll_link,r_ankle_roll_link`; hands:
`l_wrist_pitch_link,r_wrist_pitch_link`; required recovery body:
`neck_pitch_link`. Default goals select the 27 action joints, in action order. The existing
tracked-body order has 14 entries and must remain explicit.

The historical RX-P2 factory supports implicit PD and a torque-speed controller.
**TN is outside this task.** The existing implicit/no-delay option may be used
after its real asset dependencies are available. A shared delayed-PD configuration
requires explicit private asset-factory calibration; it must not be substituted
for the torque-speed model by guesswork. Shared Trainer/Replay/ManagerBased
robot-name branches are not an integration mechanism.

Normalized motion requires `fps` (one 50 Hz value), matching `robot_name`,
`joint_names`, `body_names`, `joint_pos`, `joint_vel`, `body_pos_w`,
`body_quat_w`, `body_lin_vel_w` and `body_ang_vel_w`.
Declare schema 1, world Z-up/X-forward, metres/radians/seconds and wxyz for new
adapters. Joint arrays are T×J; root/body positions and velocities are T×B×3;
quaternions are T×B×4. A 27-joint motion may omit the two neck coordinates only
when the fixed-servo targets explicitly supply them. Body names must include
the root; all declared body arrays must match their order. Retain source sampling,
conversion metadata and unpadded endpoints. See the
[existing data contract](../../robot-onboarding.md#data-checkpoint-and-provenance-contract).

Receipt is followed by existing prepare validation, real ManagerBased
initialization/reset, action scatter/servo checks, FK and native/analytic
observation comparison, bounded original-Trainer training/save/resume, and
complete-catalog strict/full_clean evaluation. Reference execution is the
initial acceptance choice; defaults and G1 parameters are not changed.
Passing a synthetic fixture cannot satisfy any of these RX-P2 acceptance gates.

## Minimum mature G1 input

Preferred artifact: the original `model_6600.pt`, SHA256
`c4d4c8188f91c4683464e64bf7ccb5c4c99047386f906950e5e7e4253705cf51`.

Supply the actual file and its source/run identification. Its embedded
configuration/provenance should identify the original ManagerBased Newton
recovery run. If those records are separate, include the exact same-run
configuration and manifest; missing settings will not be guessed.
The already verified G1 dataset need not be transferred again unless provenance
shows a different source or conversion.

[Historical evaluation](2026-11-08-g1-6600-evaluation.md) identifies training
revision `61cdbfe36f1eb08d7294f5214ee25c204874762a`.
The later [6600→6610 bounded-check record](2026-11-12-newton-reset-history-short-check.md)
rehashes the same starting 6600 file and records the original configuration:
Newton, recovery, 2560 environments, delayed PD max delay 4, policy 4096/horizon32,
WM 2048×10/window 8, replay 1000/refill 64.
Its Windows cu130 results do not establish controlled parity with a Linux cu128
run, and the record does not make either checkpoint currently accessible.

After receipt: verify the hash and saved configuration, then use the existing
`scripts/run_g1_evaluation.py` entry on all 40 clips with both profiles.
Compare frozen pre-PR19 main 753e191 against the candidate using the same actual
checkpoint, data, runtime and protocol. Declare tolerances first; compare
per-clip endpoints, termination, coverage and metrics. If differences affect
the conclusion, rerun the original baseline as needed and report any remaining
non-equivalence. Do not replace the mature file with newly trained smoke weights.

## Remaining engineering audit and bounded fix

| Area | Audit result |
|---|---|
| Neutral CLI/task configuration | Delegates existing runtime; G1 wrappers retained; no second Trainer |
| Prepare failure handling | Confirmed omission: vector `fps=[50,60]` returned preparation success |
| Dimensions/order | Existing named RobotSpec/layout bindings and non-prefix-action tests retained |
| Checkpoint compatibility | Ordered identity and execution/control checks remain distinct from provenance; old schemas explicit |
| Provenance/evaluation | Existing input identity checks and original endpoint protocol retained |
| Environment | No reinstallation or migration. Existing env.sh selects the retained reference runtime; PR19's compatible fresh-install evidence applies to its separately recorded corrected environment, not every older venv |
| Documentation/publication | Corrected synthetic default-goal documentation (four action joints, not all five states); clarified resource status and receipt gates; private inventories excluded |

The fps defect is reproduced through the actual prepare CLI. The fix reuses
the existing `_scalar` validator instead of silently taking element 0.
Empty, multi-value and multi-value-with-NaN encodings now raise a clear
`ValueError`; both scalar 50 and legacy single-element [50] remain accepted.
Three new invalid cases failed before the fix; all 26 focused preparation,
synthetic-input and robot-contract tests pass afterward. The malformed CLI
case now exits unsuccessfully. This changes input validation only, not sampling,
training mathematics, control or defaults.

No additional runtime defect was confirmed by this scoped audit. This is not
a claim of exhaustive correctness. No new GPU smoke run or mature evaluation
was performed without the missing inputs; earlier native evidence remains
[separately reported](2026-12-02-engineering.md).

The outstanding states are distinct: shared engineering and synthetic native
integration accepted; real RX-P2 native acceptance awaiting receipt; mature G1
regression awaiting an accessible checkpoint; policy quality and convergence
not established by this follow-up.

Ten additional motion/goal regressions pass. Read-only independent review found
no actionable issues in the code/documentation changes; it did not independently
repeat private resource inventories or claim missing native/policy acceptance.
