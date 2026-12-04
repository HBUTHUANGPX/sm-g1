# Grouped actuator execution acceptance — 2026-12-04

ManagerBased training, checks and evaluation now share grouped delayed-PD
initialization. Reference actuator execution and obsolete G1/evaluation grouping
wrappers are removed. Asset factories retain named per-joint descriptions;
implicit control remains delegated to the native backend.

Independent joint delays, draw order, PD gains/limits, reset history and the
checkpoint control contract are unchanged. FK/recompute modes and gradient
finite checks are unchanged. Explicit legacy grouped CLI options remain accepted;
reference actuator options now fail rather than silently changing an experiment.

## Evidence

- Base: f828ad06256f43472b69e6e68aa89af3d6ba0a9d.
- Published implementation: 04ea211112efe8ec5a7f022c9f69e3d5a462e8d8.
- Server validation commit: f7a705c2c2d1aef84aaedbcd941efb0329b603cd.
  Both have identical tree 1b8db7e541bd31a87d3694036ed50e92209aa164;
  connector publication was required because shell Git credentials lacked write access.
- Source/CUDA parity: `SUPERMIMIC_CUDA_PARITY=1 pytest mimic_baseline/tests/g1 -q -rs`:
  **422 passed**, no skips, 62.22 s.
- Native: `pytest mimic_baseline/tests/g1_gpu mimic_baseline/tests/native_robot_gpu -q -rs`:
  **24 passed**, no skips, 137.09 s. Real resources were configured explicitly.
  Includes G1 delay/goal-mode checks and synthetic ManagerBased preparation,
  observation/action/FK checks, both goal modes, short training, resume, recovery
  and both complete fixture-trajectory evaluation protocols.
- Native controller differential validator (`validation.evaluation_actuators --training`):
  **92,800 exact joint-transition comparisons**, delay bounds 0/4, matching RNG,
  selective/empty/full resets, zero-time sync writes and gain/limit writes.
  Independent-joint controller construction exists only as the validation oracle,
  not as a selectable ManagerBased execution path.
- RTX 4090; Python 3.12.16; PyTorch 2.11.0+cu128; existing fixed Newton/Warp environment.
- Independent code review: no high/medium findings.

The initial dirty-tree native run had 22 passes and two fixed-evaluation provenance
refusals. The clean committed rerun above passed all 24. Initial PR CI also caught
a stale publication-manifest entry for the deleted wrapper; the entry was removed
without weakening the publication check.

No formal training, mature-policy quality evaluation or end-to-end speedup claim
is part of this change. Existing formal experiments and private resources remain
preserved. RX-P2 real-motion availability is unchanged.
