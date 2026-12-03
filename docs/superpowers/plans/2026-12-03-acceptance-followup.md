# Remaining acceptance follow-up
Goal: close evidenced omissions after PR19 without repeating accepted refactoring.
Baseline: main11870cf. Existing authorized persistent workspace and env.sh retained.

- [x] Audit available local/remote project roots and historical results for RX-P2 assets/data and mature G1 weights. Record search scope and exclusions privately; publish only sanitized requirements.
- [x] Reproduce malformed multi-value fps acceptance through the existing prepare CLI. Add focused regressions for invalid and valid scalar encodings; reuse the existing scalar validator, with no sampling or training changes. Verify, commit and push on hpx_codex/acceptance-followup.
- [x] Document exact RX-P2 APIs/assets/control/data contracts, legal provenance and minimum native acceptance; distinguish unavailable artifacts from historical results. Audit existing entrypoints, contracts/provenance, environment and release documentation. Do not claim native or policy acceptance without inputs.
- [ ] Validate documentation/publication boundary, commit/push, integrate through PR and successful CI. Preserve private artifacts and do not resume formal training or remote machines.

Evidence: actual malformed-fps prepare CLI returned success before the fix and now rejects it; three regressions RED then26 focused checks GREEN. Metadata-only scan:77 model/last records, maximum iteration12, no mature artifact. Handoff confirms RX-P2 configuration on Mac and historical mature G1 origin on Windows, without current transfer/access. Synthetic default-goal documentation corrected to action order; runtime unchanged.
