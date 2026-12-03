# Learning restructuring execution ledger

- Batch 1 started from clean main d2ce05c on hpx_codex/learning-restructure.
- Runtime: Python 3.12.16, Torch 2.11.0+cu128, Newton 1.6.1, Warp 1.17.0, MuJoCo-Warp 3.12.0, RTX 4090. Allocator overrides unset. IsaacLab submodule e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4; installed distribution metadata says 28.0.0, source pin is authoritative.
- Baseline is an isolated fixed-revision worktree; private runtime and completed experiments unchanged.
- Ruling: frozen test modules load from Git history and CI fetches history, rather than shipping duplicate implementation fixtures. Release-only tests skip the Git comparisons explicitly; native acceptance runs from a checkout.

- Pre-flight interfaces: Task 2 model/factory ABI feeds 4/5; Task 3 Replay API feeds 4; Task 4 ownership feeds 5/6. No signature conflict; keep thin old exports and one owner. Task 1 fresh baseline: 299 passed; focused ABI/import/architecture tests 28 passed.

- Task 1 complete: b3a427e; baseline 299 and new suite 301 passed. Publication hygiene passed with python3 (bare python unavailable outside activated env).
- Task 2: network ownership test RED (missing package), 16 baseline math/ABI cases GREEN before move; after move focused 26 passed. Existing behavior SHA256 values unchanged; only model function locations relocated. Shared _mlp lives once in networks/layers.py because three network families consume it.

- Task 2 complete: 2bad510, formatting-only follow-up 194e29a; 318 passed.
- Task 3 complete validation: 332 passed; 12 old Replay semantic cases passed before relocation, two ownership tests RED then GREEN. Original behavior digests retained using explicit inverse extraction metadata (restore owner-field accesses and signature before hashing); no numerical expression is exempt. Single buffer owns data/cache; helpers receive references, scalars and callbacks. Hot-path delegation requires paired profiler acceptance in Task 6.

- Task 3 committed: 655b8e7. Task 4: complete real update/logging cycle and resume versus weights-only tests passed against frozen baseline before and after extraction; ownership import test RED then GREEN. Full source suite: 335 passed (41.27s). Three numerical Mixin digests unchanged; only _log and save_checkpoint fingerprints individually updated with before/after and parity evidence. Metrics consume already-computed tensors; snapshot callback preserves serialization timing.

- Task 4 committed: 649ac87. Task 5: six composition tests RED then GREEN; 341 source tests passed (42.15s). Pure execution identities, native snapshot, input validation and provenance now have canonical owners with finite compatibility exports. Existing mode bodies extracted; argument precedence retained. Adapter initialization failure now closes the successfully-created native environment, once. One old monkeypatch target updated to canonical control snapshot module. Existing behavior hashes unchanged.
- Ruling: capability rejection covers actual selectable unsupported CLI combinations and existing perception-checkpoint rejection; no new capability framework. Private task artifacts remain outside Git and the durable public ledger records the remote execution (instead of local skill workspace scripts); retain evidence through delivery rather than delete native logs.

- Final review fixed: host policy/critic declared generic callable despite reading network members. New static-host test RED then GREEN; actual Policy/Critic types and transparent casts in existing recurrent-only branches, with no supported-path runtime change. Stripping the casts exactly restores each affected old AST digest before individually recording its new digest. Whole suite: 342 passed (43.10s).
- Final minor (deferred): inverse Replay body fingerprints do not cover helper defaults/delegation binding; current binding is correct and sample/RNG/signature tests cover behavior. No claim that an AST body hash alone proves ABI.
- Final Ruling: reviewer did not judge running native/performance/final CI; executor verifies them below. Policy quality, RX-P2 real motions and cross-backend equivalence remain expressly outside this finite restructuring.

- GPU fixed-transition full learning/logging comparison made reproducible via SUPERMIMIC_CUDA_PARITY=1 and the same public test fixture. Five cycle/checkpoint/static-contract tests passed in 6.92s, including exact CPU and CUDA model/gradient/optimizer/checkpoint RNG parity. This isolates learning from native contact/reset stochastic branching; it is not physics acceptance.

- Task 6: final clean e888a1f combined source/CUDA/native regression: 368 passed, 12 deprecation warnings, 203.92s. Hygiene and compileall passed. Earlier d0293ac native 25, RX-P2 diagnostic assembly (80 finite steps/selective reset) and G1 all-40 strict/full_clean artifact validation passed. 80 sanitized records are published; private resources remain private. Same-input CPU/CUDA learning is exact; native closed-loop training differed and is explicitly not an equivalence proof. Baseline/candidate/repeat profiler 7.1183/6.9428/6.9022s, no OOM/retries, no stable performance claim.
- Docs reconcile canonical owners, compatibility, commands, provenance and unsupported capabilities. Final integration/CI and merge-tree check are tracked in the associated PR and final delivery, not represented by old test results.
