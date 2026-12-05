# Multi-robot engineering closure
Baseline: main 753e191bb7deefe651c73c2ff5ae07c1bc4240a7, PR18.
Spec: user phase-two request, existing multi-robot design and architecture.
Keep original ManagerBased, Trainer, Replay, numerical kernels and G1 defaults.
User explicitly reauthorized the existing private persistent CPFS workspace after mount inspection.
No formal training, TN, unrelated datasets, new backends or shared cross-robot policy.

## Task 1: Honest preparation
Files: runtime/configuration.py, data/motion.py, cli/train.py, tests.
Add failing missing/empty/malformed/incompatible explicit NPZ/YAML/asset tests.
Reuse MotionLib validation and RobotSpec binding before success; report validation separately from conversion.
Run focused tests and G1 preparation regressions. Review publication boundary, commit, push.

## Task 2: Robot-neutral configuration and entry
Files: existing cli/train.py, runtime/configuration.py, scripts, config presets.
Use one neutral entry delegating existing runtime, retaining G1 commands.
Separate robot/assets/control, data/format, task, algorithm, execution and evaluation using existing JSON/dataclass mechanisms.
Reject unknown/conflicting configuration and preserve resume semantics.
Test precedence, both goal modes and legacy commands; commit, push.

## Task 3: Native second morphology
Inspect RX-P2 modules/assets and matching data privately. Missing resources are explicit limits.
Create public procedural primitive robot and deterministic normalized motions if RX-P2 inputs absent.
Use fewer than 29 state joints, non-prefix actions, distinct source/URDF/simulator orders, fixed servo and explicit recovery roles.
Reuse registered asset factory and ORIGINAL ManagerBased/Trainer.
Test native initialization/reset/action/FK/observations, short training, save/full resume, full trajectory evaluation.
Retain separate >29 and continuous-joint tests; no policy-quality claims. Commit, push.

## Task 4: General full-trajectory evaluation and validation
Files: cli/evaluate.py, cli/evaluation_job.py, evaluation/*, validation/*.
Derive clip count from validated catalog; preserve G1 all-40 preset.
Reuse rollout, metrics, protocol, status, report and failure cleanup; no second evaluator loop.
Separate contract-driven native validation from G1-only actuator/FK assertions.
Test arbitrary clip count, both profiles, failure status and native synthetic chain; commit, push.

## Task 5: Compatibility and provenance
Files: existing contracts, learning/checkpoint.py, runtime/configuration.py, data adapters.
Extend current contract with task/control/model semantics where absent.
Ordered robot/task/control/model changes reject; code/data/converter digests are recorded as provenance.
Distinguish weights initialization from complete optimizer/RNG/config resume.
Record source coordinate conventions, units, quaternions, sampling, endpoints/resampling/padding.
Independently verify all local source CSVs against fixed remote revision.
Test same-width permutations, legacy checkpoint, provenance-only changes and resume; commit, push.

## Task 6: Reproducibility and acceptance
Build a fresh environment in an empty private directory with pinned Python/packages/IsaacLab; retain cu128 and driver.
Run CPU/G1 numerical gradient RNG, native delay, both goals, synthetic native training/resume/evaluation.
Search for mature G1 checkpoint, checking expected historical SHA256 c4d4c8188f91c4683464e64bf7ccb5c4c99047386f906950e5e7e4253705cf51.
If present evaluate main and candidate all40 strict/full_clean with identical input/runtime; require identical protocol/clip endpoints/outcomes and document numerical tolerances before comparison.
If absent explicitly report missing mature regression, never substitute iteration2 as mature.
Only rerun matched bounded performance when execution changes warrant it.
Independent whole-branch review; fix important findings with regressions.
Publish onboarding commands, support matrix and compact source-backed evidence; public hygiene; commit/push.
Create PR, await CI, merge, fetch and verify final remote synchronization.

## Execution ledger
- Planning: required docs reviewed; main fetched and isolated branch created.
- Source identity: 40/40 local CSV Git blob IDs and sizes match pinned remote revision ce1572906efe6157840e8474d5a0d7aa87481e74.
- Resource audit: current public RX-P2 factory imports absent rx_p2 and rx_p2_head modules; private task roots searched without a matching asset/data bundle.
- Mature checkpoint: historical report/hash found; model_6600.pt not found in inspected project roots.
- Interface preflight: prepared catalog binds RobotSpec/layout; task2 config feeds existing runtime; task3 uses registry; task4 consumes catalog/endpoints; task5 validates same resolved runtime contract.

- Task 1 complete: 9 failing preparation tests then 26 relevant passes; commit 9c1e813.
- Task 2 complete: config import regression then 19 relevant passes; commit 452f96e.
- Task 3 native check: 4 environments, 5 states/4 actions/20 observations; FK position 0, rotation 1.49e-8, reward error 1.49e-8; partial reset and native terminal preservation pass. Original Trainer 2 iterations finite. Initial warmup4 experiment failed the existing 8-transition WM window requirement; use warmup16/buffer32 integration preset, no algorithm modification.
- Task 3 complete: native training 2→3 restored optimizer counters 6→9; no Trainer/Replay robot branch. Commit b8b049f.
- Task 4: common native validation additionally proves clean observations and action/servo targets exactly equal; original G1 self-contact and armature assertions remain in its preset. Full suite 258 passed. Generic evaluation validates actual catalog and preserves G1 all40 default.
- Task 4 complete: 258 tests, native both-profile two-clip job complete; denominator regression reproduced/fixed separately (14 checks); fb7cc60.
- Task 5: execution contract regressions RED→GREEN; native save/resume and weights-only initialization finite. Python RNG was saved but not restored: reproduced with original checkpoint loader, fixed without changing Torch RNG sequence. Full suite 267 passed before final schema guards. Source verification tool independently matched 40/40 pinned remote blobs, manifest e0c278ed10bf183b4bb34f97b8c3dc0ec2e1ff770f59ed59398007ac3e5a5efb.
- Independent review (fresh agent): three Important findings; no Critical/Minor. Reproduced omitted explicit control-limit signature, grouped recovery buffer TypeError in native Newton, and missing evaluation input identity. Fix pass adds effective per-joint controller fields with explicit full_clean delay override, grouped buffer-aware invariants, and before/after shared input manifests across profiles. Grouped recovery now passes 64 env /205 steps. Review limits: policy quality, real-robot suitability, mature parity and performance remain evidence-limited; fresh installation and final documentation continue as planned.
- Final review fix pass: 282/282 CPU/URDF tests passed; each important defect reproduced before correction. Generic grouped recovery native 64 env, 205 finite steps, all delay ticks, protection and partial-reset invariants pass. No minors deferred.

- Final native acceptance: four public integration tests passed on 6ca8558, including both goal modes and reference/grouped recovery.
- G1 main753e191 vs candidateaa3e404: all40 strict/full_clean smoke outcomes/endpoints identical and all predeclared metric tolerances passed; sixteen numerical/gradient/RNG fields bitwise equal; mature6600 artifact remains unavailable.
- Clean environment: empty venv installed from 223 RECORD-verified cached wheels, then 12 pinned-source editable packages. Five dependency corrections resolve six inherited declaration conflicts; 235-package compatibility check passes. Corrected environment passes 282 source tests, four native synthetic tests with newly generated assets and six G1 GPU tests. No cold-network-install claim.
- Documentation and compact evidence complete; RX-P2/mature-policy limitations explicit. Final PR/CI integration follows the authorized workflow.
