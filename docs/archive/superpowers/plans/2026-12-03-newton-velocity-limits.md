# Newton pre-integration velocity limits

## Design and authorization
The user authorizes a shared Newton velocity-limit feature while retaining original inertia, PD, joint position limits, collision geometry and solver settings. The running G1 2560-env/6600-iteration experiment and its runtime/source export remain immutable. Private RX-P2 resources are excluded from Git.

Use an IsaacLab solver-manager extension outside the pinned submodule. A scoped SolverMuJoCo subclass inserts a Warp clamp after velocity advancement and before position advancement. Preserve upstream acceleration, activation, history, warm-start and sleeping behavior. Guard the supported upstream integration ABI; unsupported integration modes fail explicitly. No global monkeypatch or installed dependency edits.

Resolve Newton-to-MuJoCo DOF mappings once using solver indices, never robot names. Read live joint velocity limits on device. Floating roots use asset-authored linear/angular speed limits (angular degrees converted to radians), with vector-norm caps. This is not an all-body or depenetration speed constraint and cannot repair already nonfinite solver output.

Fresh Newton jobs enable the feature through shared TrackingEnvCfg and the existing CLI/configuration. Store the policy version and effective limits in checkpoint compatibility/provenance. Historical full restores retain legacy disabled semantics; never silently change their physics. PhysX remains unchanged.

## Implementation checklist
- [x] Add failing native tests for integration stage, mapped limits, multiple worlds, inactive-limit equivalence, invalid limits and nonfinite preservation.
- [x] Implement project-local solver adapter and cached mapping; validate with the pinned runtime, then commit/push.
- [x] Add shared config/CLI and checkpoint policy tests; implement default-on new-run behavior and explicit legacy restoration; commit/push after tests.
- [x] Validate actual ManagerBased synthetic/G1 paths, CUDA graph capture, selective reset and bounded train/save/restore. Retain existing G1 numerical/RNG/delay checks.
- [x] Run isolated RX-P2 collision/continuous/partial-reset checks against original-config PhysX, retaining all original asset/control hashes and recording effective limits and contacts. No real-motion acceptance claim.
- [x] Run matched bounded performance checks because the physics hot path changes; report overhead without inferring stable speedups from one window.
- [x] Independent code review and fixes completed.
- [ ] Final publication checks, PR/CI merge and remote/local main verification.

## Evidence
Baseline main: 07273483c0e295fa2e969d9f9c1a60f343fcfebb.
Prior RX-P2 failure/diagnostic evidence: docs/results/2026-12-03-rxp2-physics.md and paired JSON.
New validation artifacts stay in the private workspace; only sanitized summaries enter the repository.
