# Shared Newton velocity-limit acceptance — 2026-12-03

Candidate execution revision: `67e1866da9961cef92d4922201dc4611f1fe67ec`.
Baseline: `07273483c0e295fa2e969d9f9c1a60f343fcfebb`.
[Machine-readable evidence](2026-12-03-newton-velocity-limits.json).

## Change and compatibility

The original ManagerBased path now enables a robot-neutral, versioned
pre-integration velocity limiter for fresh Newton jobs. Joint bounds come from
the live Newton model; free-root bounds come from authored USD attributes.
No inertia, PD, joint position limits, solver settings, timestep or collision
geometry changed. No IsaacLab submodule or installed dependency was modified.

Historical full resumes/evaluations preserve disabled behavior. An actual
synthetic checkpoint produced by the baseline main (without the new config
field) resumed to iteration 3 with limits disabled. Explicit weight-only
initialization started a separate iteration-2 bounded run with limits enabled
and recorded the policy transition. An older intermediate experimental
checkpoint with an incomplete controller schema was correctly rejected rather
than silently migrated.

The running G1 2560-env/6600-iteration job and its automatic evaluation retain
their frozen revision `189be2e`; they do not receive this feature.

## Passed checks

- 297 source tests.
- 11 native solver tests: pre-position enforcement, live limits, 5/31 joints,
  replicated worlds, floating-root norm caps, three integration modes, CUDA graph
  capture, inactive-limit bitwise equivalence, nonfinite preservation, invalid
  bounds and asset-selected RK4 rejection.
- 6 existing G1 native delay/collision/goal-mode regressions.
- 4 real synthetic ManagerBased/Trainer tests on clean committed code: both goal
  modes, prepare/check/train/save/resume and complete strict/full_clean
  evaluation of both trajectories; reference/grouped recovery checks.
- G1 with the new Newton path: 64 environments, 205 finite recovery steps,
  delay ticks 0–4, protection boundaries, deterministic evaluation, partial reset
  and 3729 self-contact samples. No network or algorithm changes.
- Independent review identified cloned-root USD lookup, effective-bound
  compatibility and resolved-integrator validation gaps. All three were fixed
  and independently re-reviewed with no remaining blocking finding.

The integration tests also caught a configuration-construction mistake before
checkpoint saving: changing solver metadata after NewtonCfg construction did
not select the extension. Configuration now selects it before construction, and
native checks assert the requested policy is actually active. Failed development
logs were retained; they are not counted as passing acceptance.

## RX-P2 physical diagnostics and PhysX comparison

Robot: original **27-joint, 28-body no-head RX-P2**, restored original USD physics
layers plus the separately generated missing geometry layer and verified meshes.
All 39 original private source files retain their hashes. The user-supplied
original inertial/controller/position-limit parameters remain unchanged.
Original self-collision setting is disabled.

Both backends used four environments, seed 0, 0.005-second physics ticks,
decimation 4, the same initial fixture and programmatic action targets.
Each case completed 2500 control steps (50 simulated seconds per environment)
and nine selected-env resets; all unselected state differences were exactly zero.
Three environments ran continuously without those manual resets.

| Backend / diagnostic | Peak joint speed rad/s | Peak link linear speed m/s | Peak link angular speed rad/s | Peak sampled contact force N |
|---|---:|---:|---:|---:|
| Newton, original controller | 17.51 | 3.31 | 19.41 | 579.92 |
| PhysX, original controller | 33.89 | 4.76 | 46.02 | 103.64 |
| Newton, isolated passive comparison | 100.00 | 13.01 | 176.37 | 863.28 |
| PhysX, isolated passive comparison | 24.85 | 3.65 | 35.12 | 1055.35 |

The passive comparison explicitly zeroes gains **only in its diagnostic process**
to reproduce the earlier uncontrolled failure condition; it is not the production
controller configuration or a standing-policy test. No private source parameter
file was edited. Contact forces and table speeds are sampled every control step;
Newton additionally checked qpos, qvel, qacc, warm-start and constraint forces on
each of 10000 physics ticks in both cases, all finite.

Newton's original configured free-root limits become 1000 m/s and
17.453293 rad/s (1000 degrees/s); joint bounds remain 100 rad/s.
These do not cap every link's angular velocity. Peak contact penetration was
approximately 0.0215 m controlled and 0.0454 m passive. Such residual differences
are not hidden or corrected by changing original contact/inertial parameters.

The earlier [failure investigation](2026-12-03-rxp2-physics.md) localized the
first nonfinite values to the constraint solve after prior large finite
collision-induced velocities. This feature interrupts that escalation before
the next position integration. The current bounded tests establish finite
execution and functioning resets; they **do not establish PhysX-equivalent
contact response or universally correct collision dynamics**.

No matching real RX-P2 motions are available. Real-motion short training,
checkpoint recovery and full-trajectory policy evaluation therefore remain
unaccepted. Programmatic fixtures do not replace those inputs.

## Performance and limits

Three alternating-order windows on an isolated GPU used the G1 model replicated
to 2560 worlds, fixed-state one-step CUDA-graph replay, zero gravity and no
ground/self-contact. Median tick times were 0.76382 ms legacy and 0.76837 ms
limited (ratio **1.00596**). This narrow measurement does not establish stable
whole-training throughput. An initial uncontrolled continuous direct-solver
benchmark became nonfinite and was discarded; it is not a passing stability
result and does not describe the running controlled G1 training job.

Runtime: Newton 1.6.1, MuJoCo-Warp 3.12.0, Warp 1.17.0, Torch 2.11.0+cu128.
Supported modes and checkpoint rules are in
[Newton velocity limits](../../newton-velocity-limits.md).
Private raw logs, source scripts, checkpoints and hash manifests remain outside
the public repository.
