# Final Polish implementation plan

## Specification and global constraints

The user's five-item Final Polish request is authoritative. Base: merged PR #29, `737c0319ec4c9643d8e188e48384898b7549b413`.
Keep the original ManagerBased path and one learner/replay owner. Preserve default G1 parameter initialization, state_dict names, tensor arithmetic, gradients and RNG order. Preserve existing flat `supermimic-g1-v1` checkpoints and default checkpoint top-level schema. No formal training, dataset, physics or algorithm retuning.

Each task is independently validated and immediately committed/pushed on `hpx_codex/final-polish`, then independently reviewed. Publication is allowlisted; add new source/tests explicitly and maintain `.github/mimic-publication-files.txt`. Never publish local machine paths, credentials, data, logs or checkpoints. No subagents from implementers or reviewers.

For every task run the focused tests and all three gates using the available CPU Python environment:

```bash
uv run --offline --no-project --with torch --with pytest --with numpy --with pyyaml --with gymnasium python -m pytest mimic_baseline/tests/g1 -q
uv run --offline --no-project --with torch --with pytest --with numpy --with pyyaml --with gymnasium python .github/check_repository.py
uv run --offline --no-project --with torch --with pytest --with numpy --with pyyaml --with gymnasium python .github/check_index_checkout.py
```

Stage reviewed exact files before the index gate. Inspect staged diff for scope/publication, commit, push without force and verify local/remote SHA. Record test evidence and limits in each report. CPU tests do not establish native GPU acceptance.

## Task 1: Domain randomization single source

Read root AGENTS.md. Apply the global constraints and full three-gate commit/push cycle above. Do not spawn subagents.
In `core/configuration.py`, add `DomainRandRangesCfg.com_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = ((-0.025, 0.025), (-0.05, 0.05), (-0.05, 0.05))`.
In `envs/randomization.py`, give `EpisodeRandomization` keyword `ranges: DomainRandRangesCfg = DEFAULT_MDP_CFG.domain_randomization`; pass `self.mdp.domain_rand_cfg` at ManagerBased construction. Replace internal TRAIN_*_RANGE constants with supplied ranges, including Newton ground-friction setup; calibration sampling uses plus/minus calibration_scale. Keep evaluation constants unchanged. Preserve RNG draw sequence/shapes and axis-by-axis COM arithmetic exactly; com_scale remains 0.05, independent of asymmetric sample extents.
Add focused CPU tests comparing frozen default sampling/normalization and next RNG value, custom ranges, selective reset and constructor plumbing. Use shared config tests instead of obsolete constants where necessary. Do not broaden to JSON parsing (Task 2).
Include this plan and manifest entry in the first validated commit.

## Task 2: MDP configuration JSON and checkpoint lifecycle

Read root AGENTS.md. Apply global compatibility and full three-gate commit/push cycle. Do not spawn subagents.
Wire `RunConfig`, `task_config_values`, `resolve_run`, `checkpoint_runtime`, `cli/train.build_tracking_mdp`, saving/loading and both evaluation entry paths. JSON accepts `mdp.reward`, `mdp.noise`, `mdp.recovery`, `mdp.domain_randomization`; task accepts `term_height`/`term_tilt`. Validate unknown fields, exact types (reject bool as number), finite values and valid positive/nonnegative/probability/range domains before runtime/model allocation. Preserve legitimate zeros and negative penalty weights.
Represent MDP using MdpCfg, not parallel flattened storage. Define and document a versioned top-level `mdp` checkpoint extension, omitted for defaults; parse it strictly in resume, init-weights, evaluation and direct checkpoint preflight. Existing flat task thresholds remain valid input aliases and old checkpoint ABI. Resolve thresholds once, reject same-source duplicate aliases (task plus mdp.reward), reject contradictory saved extension versus flat config, and reject requested resume/init-weights mismatch before mutation. Omitted input restores saved configuration. Default checkpoint key set and flat config remain exactly unchanged. Timing JSON is outside this task's requested four subgroups; reject unsupported timing changes instead of silently ignoring them.
Add CPU tests for nondefault reward/domain ranges/noise/recovery, JSON malformed values, defaults and sparse legacy config, extension roundtrip, evaluation consistency, init-weights/resume mismatches, and preflight no mutation. Follow actual caller signatures and keep necessary compatibility.

## Task 3: Orientation ownership and algorithm cohesion

Read root AGENTS.md. Apply global compatibility and full three-gate commit/push cycle. Do not spawn subagents.
Remove `SuperMimicAlgCfg.actor_relative_orientation`; `ActorCfg.use_relative_orientation` is the sole structured setting. Preserve legacy_bindings flat actor_relative_orientation and JSON algorithm.actor_relative_orientation aliases, mapping to actor.use_relative_orientation. Reject duplicates in one source even if equal. In both algorithms use `bool(getattr(self.policy, "relative_orientation_dim", 0))`; remove cross-layer synchronization. Preserve historical checkpoint config order and semantics, optional algorithm behavior and RNG.
Independently commit this ownership fix once validated, then extract stateless math from `learning/algorithms/supermimic.py` into lightweight modules such as returns.py and diagnostics.py. Target approximately 650 physical lines or fewer with clear explicit inputs/outputs and meaningful boundaries. Keep all public method signatures and hooks, math ordering and RNG calls intact. No Mixin, giant host argument, forwarding-owner facade or compressed unreadable code to meet line count. Keep state/optimizers/replay in the existing algorithm. Add focused tests as needed; existing frozen-oracle full-cycle equality is mandatory. Commit/push the extraction separately.

## Task 4: Unified inference API

Read root AGENTS.md. Apply global compatibility and full three-gate commit/push cycle. Do not spawn subagents.
Add `Policy.act_inference(self, obs_hist, goal, *, state=None, reference=None, perception=None, relative_orientation=None) -> torch.Tensor`. Automatically compute or accept noiseless relative orientation when self.relative_orientation_dim requires it. Follow the actual existing geometry convention and validate required inputs. Forward then clip_action using self.action_limit. Do not modify raw forward or checkpoint tensors.
Update evaluation/rollout.py to prefer this API, retaining the existing compatible route for simple function/Mock policies. Add CPU tests comparing old evaluation actions and new API, clipping, relative orientation on/off, explicit orientation, perception forwarding and lightweight callable fallback. Keep full-clean/strict semantics and default numeric/RNG behavior.

## Task 5: Hygiene and final delivery documentation

Read root AGENTS.md. Apply global compatibility and full three-gate commit/push cycle. Do not spawn subagents.
Move learning/utils/logger.py __all__ to file end and include TrainingLogger. Delete .github/g1-behavior-contract.json and .github/check_behavior.py; remove historical dead loads/assertions in test_architecture_contract.py and all live stale references. Preserve numerical frozen-oracle tests and useful structural tests.
Define one named GOAL_JOINT_VEL_SCALE = 0.1 in the appropriate shared data module and use it for the four repeated goal joint velocity scalings in data/motion.py and data/reference.py; preserve exact operations.
Update publication manifest and architecture/configuration documentation to describe actual Final Polish API, extension and evidence. Record compact acceptance results in docs/results/2026-12-04-final-polish.md. State native skipped checks honestly. No additional policy work.

## Final acceptance

One independent whole-branch review after all task reviews, with a bounded repair wave if needed. Full exact-head checks and PR CI must pass before merge. Sync clean main and verify merge SHA and final source checks. Report commits, pushed branch, PR/main and test evidence. End this bounded task.
