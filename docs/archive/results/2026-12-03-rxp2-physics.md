# RX-P2 asset and physics diagnostics — 2026-12-03

The original 27-joint, no-head RX-P2 can run its private original actuator configuration through the existing ManagerBased environment in both Newton/MuJoCo-Warp and ovphysx. This is a bounded physics/control diagnostic, not real-motion training, balance-policy acceptance or backend equivalence. Matching motion data is still unavailable.

## Asset provenance and conversion limits

All 39 received source files remain byte-identical. The private mesh receipt contains 28 verified STL files. The original USD was missing its geometry payload; no original payload was found in the authorized received resources.

Two separate private assets were tested:
- **URDF re-export:** the new standalone importer generates complete independent layers. Mass, COM, inertia, transforms, joint axes/limits and dependencies pass explicit tolerances. All 28 visual and 21 collision geometries match source vertices/primitive dimensions. Mesh collision remains convex-hull approximation.
- **Original layers restored:** copy the original eight USD layers unchanged and add only the independently generated geometry payload. References resolve and geometry matches. However, the original USD inertia tensors differ from the supplied URDF (maximum component difference 0.00541018 kg m²). This existing discrepancy is preserved, not repaired.

These assets are not physically interchangeable. The new importer authors joint API schemas with implicit MuJoCo limit-response defaults; the original layers lack those API defaults. A geometry/mass check alone would miss this change. The comparison below uses **original layers restored**, with identical asset and control setup within each backend pair. The independently re-exported asset is retained as a separately labelled comparison.

The public converter records source/output hashes, explicit conversion options and runtime versions; it deliberately reports physical_equivalence_validated=false. Operators must audit effective simulator parameters, including schema fallback values, after loading. Conversion is not a claim of physical equivalence.

## Matched original-layer comparison

Seed 0; one environment; physics dt 0.005 s; decimation 4; zero initial joint pose; original root height, armature, actuator parameters and disabled self-collision. Controlled mode applies a labelled small sinusoidal joint target. Passive mode sets only PD gains to zero in its isolated process. No learned policy or real tracking data is involved. Physics-specific USD variants are selected explicitly; Python actuator execution is retained in both backends.

| Backend | Mode | Result |
|---|---|---|
| Newton/MuJoCo-Warp | Original PD | 1000 control steps / 4000 executed physics steps; finite at control-step samples |
| ovphysx | Original PD | 1000 control steps / 4000 executed physics steps; finite at control-step samples |
| Newton/MuJoCo-Warp | PD disabled | Nonfinite detected at control-step index 43; preceding sampled joint-speed peak 2238.80 rad/s |
| ovphysx | PD disabled | 1000 control steps / 4000 executed physics steps; finite at control-step samples |

Contacts are measured force signals from the base and both ankle bodies, not candidate-pair counts. All four runs show nonzero contact forces. Force peaks and trajectories differ; no numerical-equivalence claim is made. The JSON records sampled peaks, interval and outcome.

Explicit canonical-to-simulator joint mapping and target writes are checked in these original-layer runs. A separate four-environment controlled run verifies partial reset with zero observed change in unselected environment state. Actual actuator CPU tests cover hard/soft torque clipping, three delayed command histories, nonzero delay and partial reset. Aggregate joint response alone is not used as proof of index correctness.

## Nonfinite source and isolated interventions

The original direct-URDF passive probe remains preserved. Its failure step varies with numerical execution; instrumenting the forward stages reproduced step 118. Position/velocity processing and unconstrained acceleration were still finite, but already extremely large. The constraint solve first produced nonfinite efc_force, qfrc_constraint and qacc; position integration had not yet run. Earlier contact/limit activity and increasing speeds precede that overflow.

- Removing ground contact alone leaves the direct probe finite for 2000 steps.
- Increasing capacity was not needed: recorded contacts/constraints remain below configured bounds.
- Disabling state synchronization does not remove the failure; CPU MuJoCo also emits BADQACC and resets its simulation time. Its apparent later finite state is not a pass.
- Restoring armature alone postpones but does not eliminate the direct-probe failure.
- The direct importer and original USD layers derive underdamped joint-limit response from limit gains, while the new USD schema supplies different solref defaults. Changing only the direct probe's compiled joint-limit solref to the re-exported values yields 2000 finite steps.

A stronger comparison uses the original-layer ManagerBased passive case with CUDA graph capture disabled solely for instrumentation. All cases retain that same execution choice:
- Baseline: first nonfinite at physics substep 187; preceding states and contacts are saved.
- Only compiled joint-limit solref changed to (0.02, 1), enforced at each solver step: 4000 physics substeps finite.
- Only generalized velocity clamped after velocity update and **before position integration**: 4000 physics substeps finite. Joint limits are mapped by name; free-base component bounds are separately specified. This diagnostic is not an implementation of PhysX's depenetration-velocity constraint.

A one-time solref assignment was replaced before the first solver call and is not counted as a valid isolated intervention. The corrected trace records effective first-step input/output values. Failed diagnostic-script attempts are preserved separately.

The installed Newton solver explicitly does not enforce joint_velocity_limit. A field being populated is therefore insufficient. Post-step clipping in the direct probe still fails; an earlier integration hook prevents nonfinite state over the tested window. The first exploratory hook used an all-DOF bound, and a distinct later run used correctly mapped joint bounds; those artifacts remain separately labelled. The direct-probe clipping runs still exhibit large corrections/convergence warnings and are **not** physical-validity acceptance.

Evidence supports contact-triggered velocity/constraint divergence, with joint-limit response and missing effective velocity enforcement as causal contributors. It does not prove malformed collision meshes, a single sole cause, or that lack of PD makes failure normal.

## Engineering outcome and next decision

The shared code changes are limited to a source-preserving standalone conversion tool and two native actuator compatibility fixes: the velocity argument to effort clipping and registration of replacement delay buffers for native reset. No new Trainer, algorithm, motor law, production velocity cap or solver parameter change was introduced.

Before selecting a production RX-P2 physics contract:
1. Decide which supplied asset is authoritative for inertia; retain the recorded original-USD/URDF discrepancy until resolved.
2. Make joint-limit response explicit instead of depending on importer/schema defaults.
3. If adding Newton velocity enforcement, implement and test its precise integration-stage semantics, including floating-base and articulated limits. Do not equate component clipping with PhysX depenetration limits.
4. Revalidate contacts, reset, control and recovery under that explicit contract.

These are concrete follow-up physical-semantic changes, not silently applied fixes. User authorization in this phase covers diagnostic comparisons; production physical parameters remain unchanged.

## Verification and remaining scope

- 295 source/native-actuator CPU tests passed.
- G1 native delay/collision checks: 5 passed; state-relative native CLI goal regression separately passed with the correct existing data root.
- Independent code/evidence review found no blocking public-code defect and required the sampling and intervention distinctions reflected above.
- Private files, derived USD, motion fixtures, logs and detailed traces remain outside the public repository.
- RX-P2 real-data short training, full training resume and full-trajectory tracking evaluation are **not completed**. Procedural diagnostics do not replace them.
- The historical mature G1 checkpoint remains unavailable. The separately authorized fresh G1 2560-environment/6600-iteration run and its automatic all-40 strict/full_clean evaluation job were not modified. A new checkpoint will not be described as a historical same-weight regression.
- No general multi-backend product support is added by this focused PhysX comparison.

See the paired machine-readable report for measured results and artifact digests. Upstream documents the [MuJoCo velocity-limit limitation](https://newton-physics.github.io/newton/stable/api/_generated/newton.solvers.SolverMuJoCo.html) and [PhysX collision-response tuning](https://github.com/NVIDIA-Omniverse/PhysX/blob/main/ovphysx/docs/guides/collision_tuning.md).
