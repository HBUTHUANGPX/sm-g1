# Multi-robot ManagerBased Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Add robots through descriptions, data adapters and task presets without editing shared ManagerBased, Trainer or Replay implementations.

**Architecture:** Immutable RobotSpec plus TaskLayout supply explicit ordered dimensions and mappings. Shared data/FK/learning code consumes these contracts; runtime composes robot presets and native Manager terms.

**Tech Stack:** Python, PyTorch, Isaac Lab v3.0.0, Newton/OVPhysX, pytest.

**Spec:** docs/superpowers/specs/2026-12-02-multi-robot-design.md

## Global Constraints
- Original ManagerBased lifecycle and Trainer remain authoritative.
- Preserve G1 values, gradients, random draws, checkpoint parameter names and evaluation endpoints.
- No new backend, TN, perception or formal training.
- Public files only; no data, credentials, checkpoints or machine-specific configuration.
- Each independently validated change is committed and pushed immediately.

## Review Focus
- Same dimensions with different joint order must not load an incompatible checkpoint (Task 6).
- Non-prefix action sets and permuted source/simulator orders must round-trip (Tasks 1, 3, 5).
- Missing or duplicate names and unsupported joint types fail before stepping (Tasks 1, 3, 4).
- Fixed servos and passive/missing motion coordinates must not silently acquire zero targets (Tasks 3, 5).
- Resampling, padding, cache identity and full trajectory endpoints remain separate (Tasks 3, 6).

## File structure
All source paths below are relative to mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic. Retain current folders. Add contracts/{robot,layouts}.py and robot presets/registry; keep shared numerical kernels in core, storage in data, models in learning and native integration in envs. Avoid forwarding-file proliferation.

### Task 1: Explicit robot and tensor contracts
**Files:** create contracts/{__init__,robot,layouts}.py; tests/g1/test_robot_contracts.py.
**Interfaces:** RobotSpec validates ordered joint/action/body names and recovery roles; TaskLayout exposes state/observation/goal/xi/critic widths and slices; named_indices(source, selected) validates exact mappings.
- [x] Write failing tests for 5 joints / actions (3, 0), duplicate and missing names, G1/RX-P2 historical widths, schema identity.
- [x] Run new tests, observe failure; implement frozen contracts without simulator imports.
- [x] Run contract and existing CPU tests; inspect diff, allowlist, commit and push.

### Task 2: Dimension-independent learning and analytic MDP
**Files:** core/mdp.py; learning/{models,replay,trainer,world_model_update}.py; runtime/configuration.py; tests/g1/test_robot_learning.py.
**Interfaces:** optional explicit layout in WorldModel, Policy, ReplayBuffer and MDP; legacy constructors retain legacy dimensions; layout drives unflattening, xi normalization, noise and loss floors.
- [x] Add failing small-robot forward/backward/replay/history tests; preserve exact G1 legacy comparison.
- [x] Replace global runtime dimension assumptions with layout fields; retain constants only as legacy API defaults.
- [x] Verify values/gradients and full CPU suite; record intentionally parameterized function fingerprints separately from untouched bodies; commit and push.

### Task 3: Shared data loading and named motion binding
**Files:** data/{motion,reference,lafan1}.py; tests/g1/test_robot_motion.py.
**Interfaces:** MotionLib consumes kinematics/spec and explicit action indices; ReferenceBatch carries goal indices; source adapter validates explicit robot/schema identity.
- [x] Add failing 5-joint permuted NPZ and non-prefix goal tests including padding and gradients.
- [x] Replace fixed packing slices and root-name inference; implement explicit missing-joint policy and cache metadata.
- [x] Verify original LAFAN1 tests and synthetic source errors; commit and push.

### Task 4: Shared kinematics and robot presets
**Files:** core/kinematics.py; robots/{registry,rxp2/...,g1/...}; shared optimized FK module; tests/g1/test_robot_kinematics.py.
**Interfaces:** generic URDFKinematics accepts RobotSpec; reference/lean/bounded share topology contract; G1 and RX-P2 wrappers retain documented imports.
- [x] Add failing generic topology/action-order and unsupported-joint tests.
- [x] Extract robot metadata from generic FK and optimized execution from G1; register explicit presets.
- [x] Verify FK forward, gradients, copy/double behavior and bounded memory tests; commit and push.

### Task 5: Generic ManagerBased composition
**Files:** envs/{manager_based,randomization,grouped_actuators,configs/*,mdp/*}.py; core/recovery.py; runtime/configuration.py; cli/train.py; tests/g1/test_robot_managers.py.
**Interfaces:** preset factory supplies asset/config/kinematics; binding supplies action/sim/body mappings; layout supplies calibration and COM slices; shared recovery roles retain four-group semantics.
- [x] Add failing permuted action/reset/calibration tests and generic preset construction checks.
- [x] Remove robot selection from shared environment; use named scatter/gather and explicit inactive-joint behavior; separate backend composition from G1 identity.
- [x] Verify original manager/reset/delay tests plus new generic tests; commit and push.

### Task 6: Checkpoint, evaluation and native acceptance
**Files:** learning/checkpoint.py; runtime/configuration.py; cli/*; evaluation/*; docs/architecture.md; docs/results/2026-12-02-multi-robot.md; relevant tests.
**Interfaces:** serialized ordered robot/task contract and explicit legacy G1 adapter; generic model assembly; existing G1 entrypoints remain compatible.
- [x] Add failing same-width/different-order resume tests and layout-driven evaluation metrics.
- [x] Implement schema validation and fixed entrypoint integration; test old checkpoint model/optimizer compatibility.
- [x] Run full CPU/native suites, 2560-env bounded Newton health and both 40-clip full-length profiles using isolated outputs; compare baseline and candidate on same inputs/runtime.
- [x] Record precise limits, timings, memory and numerical results; complete fresh whole-branch review and fix important findings with regression tests.
- [x] Commit and synchronize validated implementation changes.
- Integration gate: publish the acceptance report and merge through a PR only after source CI passes. The PR state records the merge outcome, rather than pre-claiming it in this committed checklist.

## Self-review
All six approved audit areas have owning tasks. Contracts are initialization-time objects; GPU hot paths use cached tensors. Historical RX-P2 defaults are explicit compatibility boundaries, not inferred from a root name. No claim of arbitrary robot physics support or multi-robot shared-policy training. Unknown second physical robot is covered by adversarial synthetic structure tests and documented as not physically validated.

## Final acceptance record

The inherited implementation was verified rather than redesigned. The final
executable revision is `d4ec033d2ec656b22c9d284b13fa7afa7603d3c8`; subsequent
acceptance-document changes leave executable source unchanged. See
[results](../../results/2026-12-02-multi-robot.md) and its machine-readable companion.

The whole-branch review found five important gaps. Regressions first reproduced
tail-state loss truncation above 29 joints, mismatched injected MDP coordinates,
state-relative goal-mode forwarding, unbounded continuous-joint handling, and
contradictory LAFAN1 cache metadata. All were fixed and tested. The old algorithm
hashes were retained; only the newly parameterized rollout moved into the
explicit exception inventory.

Native acceptance: 240 tests, four actuator-delay tests, the state-relative CLI
regression, 64-environment recovery, four matched original-shape 2560-environment
short-training audits, 16 exact CPU tensor/RNG comparisons, and both full-length
40-clip evaluation profiles. Simulator metrics are not bitwise equal; outcome
and numerical limits are recorded in the report. No formal training or second
physical-robot policy-quality claim was made.
