# Newton velocity limits

Fresh Newton jobs use the shared pre-integration velocity limiter. It applies to
every robot selected through TrackingEnvCfg, including G1, the public synthetic
example and locally registered private robots. It does not change inertia, PD
gains, joint position limits, collision geometry, timestep or solver parameters.

```bash
supermimic train --robot g1 --backend newton \
  --mode check --recovery --num-envs 64 \
  --data-root /absolute/private/data --log-dir /absolute/private/check
```

Use the installed command or `python -m supermimic train`; historical script wrappers are retired. Sectioned task JSON
accepts `execution.newton_velocity_limits` as a boolean. For a new legacy-physics
comparison, use `--no-newton-velocity-limits`.

## Integration and bounds

The original ManagerBased environment selects a project-local IsaacLab
NewtonMJWarpManager extension. A SolverMuJoCo subclass retains upstream forward
dynamics and integration dispatch. Its narrowly adapted advance function adds
one batch clamp after velocity advancement and before position integration.
There is no installed-package modification or global function replacement.

Each scalar joint DOF reads its current Newton `joint_velocity_limit`. Mapping
uses the solver's Newton-to-MuJoCo indices, resolved once; no robot-name branch or
per-step name lookup is involved. Fixed joints have no velocity DOFs. Invalid
initial limits are rejected; invalid live limits expose nonfinite state rather
than silently disabling enforcement.

Free roots use their USD rigid-body linear/angular speed limits as vector-norm
caps. Linear bounds are converted from stage units to metres; angular bounds
from degrees/second to radians/second. Unspecified bounds remain unbounded.
Model-only cloned environments read the corresponding USD source-world
template. This constrains generalized free-root velocity, not every articulated
link's velocity or contact depenetration speed. It is not an equivalent
implementation of every PhysX velocity/constraint mechanism.

Nonfinite solver output is retained for failure detection. Limiting velocity
cannot repair a NaN already produced by the constraint solve. It can prevent a
large finite impact velocity from being integrated into the next state.

The supported runtime is Newton 1.6.1 / MuJoCo-Warp 3.12.0 / Warp 1.17.0.
Euler, implicit and implicitfast are covered. CPU MuJoCo, RK4, ambiguous mappings
and unsupported global dynamic replication are explicitly rejected. A source
hash guard fails closed if the upstream integration ABI changes; updating that
guard requires auditing the adapter and rerunning native tests. The adapted
advance function retains upstream Apache-2.0 attribution and license.

## Checkpoints and frozen jobs

- New Newton runs record policy version 1, its integration stage, canonical
  effective joint bounds and free-root bounds in the existing execution/control
  contract.
- Full resume and evaluation preserve the saved setting. Checkpoints without
  the setting resolve to legacy disabled behavior. Enabling it during full
  restoration is rejected; dimensions alone do not establish compatibility.
- Explicit `--init-weights` initializes a fresh run. It may change this velocity
  policy while still checking robot order, network layout and the other
  execution/control semantics. Provenance records source and target settings.
- PhysX does not enable this feature. An explicit enable flag with PhysX is
  rejected.
- The completed G1 2560-environment/6600-iteration job and its automatic
  evaluation used their frozen source/runtime and retain the previous physics.
  This feature does not retrofit a running job.

Asset/data/code hashes remain provenance; actual control-bound changes are
compatibility changes. Arbitrary intermediate checkpoint control schemas are
not silently inferred or upgraded.

## Validation

See [the acceptance report](archive/results/2026-12-03-newton-velocity-limits.md).
Native tests exercise limits before position integration, inactive-limit bitwise
equivalence, CUDA graph capture, 5/31-joint multi-world mappings, live limits,
nonfinite preservation and asset-selected unsupported integrators. The public
synthetic example exercises the real Trainer, resume and both evaluation
protocols. Private RX-P2 checks are physical/control diagnostics, not real-motion
tracking or policy-quality acceptance.
