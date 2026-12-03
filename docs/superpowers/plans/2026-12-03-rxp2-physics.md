# RX-P2 asset, control and physics acceptance implementation plan

> Execute inline with superpowers:executing-plans; independent review before integration.

**Goal:** Validate the original no-head morphology and control through the existing ManagerBased path, and establish evidence for the earlier passive-probe nonfinite failure.
**Architecture:** Private source/asset factories and an explicit registered 27-joint RobotSpec feed the existing environment/managers. Existing standalone Isaac asset importers produce a separate USD. No alternate Trainer or policy implementation.
**Spec:** User-authorized 2026-12-03 continuation: preserve URDF/control/physics semantics, diagnose without changing physical parameters; actual motion may be unavailable.

## Constraints and review focus
- Preserve all 39 original files by digest; derived artifacts and company configuration remain private.
- G1 frozen source/runtime/config/job untouched; use GPU 1, bounded CPU threads and independent logs.
- Current no-head variant only; no neck asset work or retargeting.
- Distinguish importer adjustments from exact preservation: transforms, units, masses, inertia, limits, collision geometry/filtering.
- A diagnostic fixture is not actual tracking data; candidate contacts are not contact-force evidence.
- Preserve failed probes; do not infer a root cause from controller absence.

## Task 1 — Independent USD and import audit
Files: generic tools/assets/urdf_to_usd.py if an actual reusable wrapper is needed; focused asset-converter tests; private conversion/audit scripts.
- Search only received private resources for the missing original USD layer.
- Use installed standalone URDF importer with explicit destination and semantic settings; never edit source.
- Check complete layer dependencies, 28 bodies/27 movable joints, identity by names, units/axes, default transforms, masses/inertias/limits and visual/collision mappings against URDF.
- Reject or document each discrepancy before runtime use; verify original hashes.
- Test source preservation, non-overwrite and effective importer options; run native conversion/audit; commit/push publishable wrapper and tests once verified.

## Task 2 — Original ManagerBased controlled diagnostics
Files: private no-head registered preset and diagnostic fixture/runner; generic shared fixes only if proven necessary.
- Load original private actuator configuration; record effective gains, limits, armature and queue settings, dt/decimation/solver/self-collision configuration.
- Create clearly labelled fixed-pose/programmatic-target fixture for existing MotionLib/ManagerBased only.
- Validate reset, canonical/simulator action mapping, clipping and delay, measured joint response, physical contacts, continuous finite state and partial reset.
- Use actual contact/solver evidence, not merely candidate counts. No policy-quality or actual tracking acceptance claim.
- Verify relevant existing tests for any shared fix, commit/push independently.

## Task 3 — Failure forensics and integration
Files: private exact passive reproduction and captured state/solver data; sanitized public result report.
- Preserve original failure and collect first-nonfinite pre/post joint/body states, velocities, contacts, constraints, solver diagnostics.
- Compare against controlled ManagerBased using explicit asset/physics/control differences; isolate causes with bounded, labelled diagnostic comparisons.
- Do not change physical semantics to force a pass. Report unresolved causes and concrete proposals if changes outside scope are needed.
- Check only known motion sources/indexes; state real-data training/resume/full evaluation still missing if unrecoverable.
- Independent review, appropriate tests, PR/CI integration and remote synchronization.

Task 1 conversion checkpoint: five source/output protection tests pass; independent native conversion and repeat conversion both pass the declared mass/COM/inertia/transform/limit/dependency audit. Collision mesh convex hull approximation remains explicit. Detailed geometry and control checks continue in Task 2.

Task 2 checkpoint: original actuator compatibility/reset bugs fixed with RED/GREEN native CPU coverage; 295 tests passed and commit pushed. Controlled original ManagerBased diagnostics, mapping/target writes and separate partial reset passed. No actual motion acceptance.

Task 3 checkpoint: user explicitly requested PhysX comparison and velocity-limit investigation. Original-layer Newton passive failure is preserved; matched PhysX run and original-PD runs completed. Per-substep traces isolate constraint divergence and test limit-response versus pre-position-integration velocity bounds separately. New importer schema defaults and original inertia mismatch are disclosed; no production physics changes. See dated physics report/JSON.
