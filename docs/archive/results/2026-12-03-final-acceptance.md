# Final ManagerBased multi-robot acceptance

The infrastructure closure is complete at validated source revision `5b282489ad3c3690f66aab6777b92b9ea7afdaf7`, based on main `d8124ad869f81842f6f4dacfeaa3c62e58fd9313`. This final change corrects documentation and three stale module/class descriptions only. No executable algorithm, controller, termination, training or simulator settings changed. The subsequent acceptance-record commit changes documentation only; source/test/entry trees below must match the final merged tree.

| Goal | Implementation / evidence | Status |
|---|---|---|
| One original environment and training implementation | `envs/manager_based.py`, `envs/managers.py`, `learning/trainer.py`, `learning/replay.py`; independent read-only review | Complete |
| Ordered robot/task dimensions and selections | `contracts/robot.py`, `contracts/layouts.py`, registry factories, cached action/simulator bindings; source tests cover smaller/larger than 29, permutations, non-prefix actions, fixed/continuous joints and invalid schemas | Complete |
| Shared FK and model/replay widths | `core/kinematics.py`, task layout passed at CLI composition; numerical/gradient/RNG regression in 299-source-test suite | Complete |
| Prepare validation and neutral entry | `scripts/supermimic.py`, `cli/train.py`, `runtime/configuration.py`; invalid prepare tests, six help checks, native fixture preparation | Complete |
| Train / restore / full-trajectory evaluation | Public synthetic native suite actually executes original ManagerBased and Trainer, two goal modes, 2→3 bounded train/resume and both profiles with two original-length clips | Complete for supported infrastructure |
| Checkpoint/controller compatibility | Ordered contract tests, legacy goal-mode checkpoint native evaluation, actual G1 reference/grouped factory identity test; saved/current aliases canonicalized at real CLI validation | Complete |
| Native reset/control regressions | 25 native tests, zero skips; synthetic reference/grouped recovery, shared Newton velocity tests, torque-speed compatibility and retained G1 tests | Complete |
| G1 native recovery | New 64-env / 205-step check: delay ticks 0–4, partial reset, protection, deterministic evaluation and self-contact checks passed | Complete |
| Existing RX-P2 assets/control | Prior private 27-joint diagnostics retained; no shared implementation change requiring new physical investigation | Historical bounded evidence, not a new run |
| User documentation | `docs/architecture.md`, `robot-onboarding.md`, `supported-scope.md`, `newton-velocity-limits.md`, public synthetic task JSON | Reviewed; stale descriptions corrected |

Paths in the table are under the existing `mimic_baseline.tasks.supermimic` namespace unless rooted at scripts/docs. The detailed [machine-readable record](2026-12-03-final-acceptance.json) supplies source tree IDs, log hashes and newly observed recovery results.

## Final-version execution evidence

- Source suite: **299 passed**, including robot contracts, invalid preparation, legacy checkpoint handling, aliases, original numerical/gradient/RNG tests and entry composition.
- Native suite on the clean validated commit: **25 passed, zero skips** in 155.90 seconds; 12 existing Isaac Lab actuator deprecation warnings.
- Six documented neutral/G1 entry help commands passed. The onboarding fixture commands are exercised by the native suite.
- G1 recovery: 205 finite steps, partial-reset and protected-boundary assertions passed; 3688 self-contact samples in this bounded check.
- An initial native attempt was rejected when concurrent docstring editing made source provenance dirty (23 passed / 1 failed / 1 skipped). Failure artifacts were retained. After committing the documentation changes, the entire native suite was rerun from clean source and all 25 passed. No guard was bypassed.
- Independent architecture/diff review found no blocking issue. Remaining fixed defaults and G1/RX-P2 labels belong to explicit presets or historical compatibility wrappers. No additional abstraction or directory move was justified.

Validated tree IDs:

- source: `2a6120e3064fbd779378a5d83760bad2b9fc1dc8`
- tests: `2457554035e700fef56515d881ba476a1c34a5bd`
- scripts: `e068620cca4d620114ea70399745e941af0eab87`

## Evidence boundaries and stop condition

The [completed new G1 6600 experiment](2026-12-03-g1-6600-final.md) and [prior velocity/asset diagnostics](2026-12-03-newton-velocity-limits.md) are historical evidence, not rerun claims for this final revision. No additional formal training or policy analysis occurred. Original experimental files and private runtime/assets remain outside Git and were preserved.

RX-P2 still lacks matching real motions, so real-motion training/resume/full-trajectory evaluation is not accepted. This does not block the reusable infrastructure acceptance. Synthetic data only validates interfaces. Policy quality, convergence, cross-backend equivalence, passive control, heterogeneous batches, shared cross-robot policy, TN, perception, DDP and motion retargeting are outside this closure.

Completion requires the final documentation commit and merge CI to pass, the three validated trees to match main, and local/remote revision agreement. The final delivery records those checks; no further optimization project is implied.
