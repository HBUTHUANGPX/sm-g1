# G1 final evaluation follow-through

Preserve the completed 6600-iteration checkpoint, frozen training source, runtime, data and all simulation/evaluation parameters. Initial automatic evaluation failed before rollout: all 29 contract differences are the known reference/grouped controller class alias.

- [x] Reproduce and test exact alias canonicalization; preserve rejection of unknown controllers and changed parameters.
- [x] Commit/push the tested fix and create a minimal, traceable frozen-source evaluation release; retain initial failure artifacts.
- [x] Run the existing full-40 strict/full_clean entry in a persistent job with the exact final checkpoint and original execution options.
- [x] Verify checkpoint/data/source hashes, every trajectory, protocol evidence and summary/report; publish sanitized results through PR/CI.

Evidence: docs/results/2026-12-03-g1-6600-final.md and .json. PR #24 carries the fix and results; merge follows successful checks.
