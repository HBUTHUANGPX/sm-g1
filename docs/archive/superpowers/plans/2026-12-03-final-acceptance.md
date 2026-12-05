# Final architecture acceptance

Scope: audit the existing original ManagerBased multi-robot implementation, run necessary final-version regression, and align delivery documentation. No new formal training, policy analysis, termination tuning, motion retargeting, backend equivalence research or new framework.

Baseline: d8124ad869f81842f6f4dacfeaa3c62e58fd9313. Use an isolated hpx_codex task branch and private test outputs. Preserve completed formal-run source, runtime and artifacts.

1. Independently audit shared contracts, environment, FK, Trainer/Replay, CLI/evaluation and dependency direction. Separate legitimate presets/compatibility from actual defects; make only evidence-backed minimal fixes.
2. Run CPU contracts and original numerical regressions, native synthetic prepare/check/train/resume/both profiles, shared solver/actuator tests, and G1 native delay/goal/recovery checks on this deliverable source. Record skipped checks explicitly and distinguish prior RX-P2/6600 experiment evidence.
3. Correct stale support/scope text, produce a target/implementation/evidence/status checklist, validate publication boundaries, commit/push each independent change, and integrate via PR/CI. Verify final merged tree correspondence and remote synchronization.

Stop when actual defects are fixed or explicitly nonblocking, required regression and CI pass, and documentation matches implementation. Missing real RX-P2 motion remains a documented limitation, not a blocker for infrastructure completion.
