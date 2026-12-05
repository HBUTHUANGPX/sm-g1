# Final Polish acceptance, 2026-12-04

The original ManagerBased path, runner, replay storage owner, ordered robot
contracts and checkpoint format remain the execution boundaries. See the
[learning architecture](../../learning-architecture.md) for the inference API,
configuration schema and extension points.

| Change | Verification |
| --- | --- |
| Route typed MDP settings into training and restore | Seeded CPU fixtures compare default sampling, normalized context and the next RNG draw. Custom ranges exercise Newton model and PhysX scene stand-ins. CPU checkpoint tests cover resume, weights initialization, both evaluation preflights and invalid saved settings. |
| Move relative-orientation configuration to the actor and extract rollout and target math | Frozen CPU learning cycles compare initialized and updated parameters, gradients, optimizers, counters, metrics and RNG. Checkpoint tests cover historical flat and sectioned orientation inputs. |
| Share policy inference in evaluation | CPU regressions cover orientation enabled and disabled, explicit feedback, optional perception input, clipping, RNG, legacy callable dispatch and nonfinite active versus completed rows. |
| Retire the obsolete AST metadata check and name the goal joint velocity scale | Canonical imports and frozen numerical regression tests remain in the source suite. The same scalar multiplication is used at all four goal feature sites. |

The hygiene source commit `1e6c73f` passed the working-tree suite and a fresh
checkout of the Git index with **409 passed and 9 skipped** in each. Repository
hygiene passed in both checkouts. The skips comprise two CUDA actuator checks,
three opt-in CUDA learning parity checks and four checks requiring the native
G1 URDF. The commands used the offline environment below.

```bash
uv run --offline --no-project --with torch --with pytest --with numpy --with pyyaml --with gymnasium python -m pytest mimic_baseline/tests/g1 -q
uv run --offline --no-project --with torch --with pytest --with numpy --with pyyaml --with gymnasium python .github/check_repository.py
uv run --offline --no-project --with torch --with pytest --with numpy --with pyyaml --with gymnasium python .github/check_index_checkout.py
```

No native simulator run, formal training or all-40 evaluation was launched for
Final Polish. The [completed G1 6600 run and evaluations](2026-12-03-g1-6600-final.md)
are earlier evidence. At the initial hygiene checkpoint, whole-branch review
and PR CI were pending; completed source acceptance is recorded at the end
of this report.

### Final review repairs

The compatibility Trainer now saves its live height and tilt thresholds in
both checkpoint representations. A CPU round trip with height 0.3 and tilt 0.6
covers complete state and RNG restoration, weights-only loading and evaluation
configuration reconstruction. Existing sparse flat records retain their keys.

The shared JSON and checkpoint decoder validates rounded protection counts
against the replay counter's positive int32 range. It accepts 1 and 2147483647
steps and rejects durations of 1e8 and 1e20 seconds. The default remains
4 seconds (200 steps). Float32 sampling bounds, spans and normalization
divisors are checked for the domain randomizer before state installation,
including rejection of the friction interval [0, 1e40].

Both full source gates passed after each repair. The checkpoint writer change
had 410 passes and nine skips per checkout. The numeric validation change had
411 passes and the same nine skips per checkout. Repository hygiene passed
for each worktree and indexed checkout. These results cover CPU source
regression. Final PR review and CI are recorded separately.

### Completed source acceptance

The independent whole-branch review and scoped repair review at `875e5dc`
closed all three findings with no residual source issues. The controller
reran the full suite (**411 passed, 9 skipped**), repository hygiene and the
independent Git-index checkout (**411 passed, 9 skipped**) on that exact head.
PR #30 Source checks run `47265541058` passed, including compilation,
publication hygiene and the full CPU suite on Python 3.12 / PyTorch 2.11.0.
The PR record carries the final integration status and subsequent CI runs.

The configuration boundary remains explicit: JSON accepts the four documented
MDP groups, while timing changes are rejected. The task height/tilt fields are
input aliases for reward thresholds; specifying the same threshold twice in
one input source is rejected. Callers must remove duplicate aliases, and a
future timing feature would require its own simulator/model validation.

### Completed CUDA and native acceptance

Fresh server validation on main fb9eb50ee7729cc2ccab0b94634453c3079c65be
completed all three stages in order, with exit code 0 for each. No production
code repair was required. Original formal training and evaluation artifacts
were preserved. Compact machine-readable evidence is in
[final-polish-native.json](2026-12-04-final-polish-native.json).

1. The requested combined source/CUDA/native suite passed **445 tests, zero
   failures and zero skips**, in 224.04 seconds. The 12 warnings are existing
   actuator API deprecations. SUPERMIMIC_CUDA_PARITY=1, G1_TEST_DEVICE=cuda:0,
   G1_TEST_URDF, G1_TEST_DATA_ROOT and SUPERMIMIC_NATIVE_DATA_ROOT were set to
   actual prepared private resources; the earlier nine skip conditions were
   not used to bypass validation.
2. evaluate_g1.py --dry-run successfully deserialized and validated the exact
   completed December 3 model_6600.pt, SHA256
   339db1e41e541792eee56dbb7d3a906ae32a735396a10d93e43f6e7775290f7b.
   It resolved Newton, recovery enabled, delayed_pd/max_delay4, seed0,
   strict/reference execution and the original 40 trajectory lengths.
   No simulator was launched. This is the new completed formal experiment,
   not the unavailable historical home-machine checkpoint.
3. The existing profiler/CLI resumed the same checkpoint for exactly two
   additional iterations (total target6602), retaining 2560 env and original
   training/network/control/recovery parameters. The final checkpoint has
   iteration6602 and finite model tensors. Saved legacy configuration differs
   only in iterations and log_dir. No velocity-limit execution policy was
   silently added to the historical contract. Original6600 hash was unchanged.

Commands (private paths supplied through environment variables):

~~~bash
SUPERMIMIC_CUDA_PARITY=1 python -m pytest mimic_baseline/tests/g1 mimic_baseline/tests/g1_gpu mimic_baseline/tests/native_robot_gpu -q -ra
python scripts/evaluate_g1.py --checkpoint "$CHECKPOINT" --data-root "$DATA" --output /tmp/eval-preflight-check --dry-run
python scripts/profile_g1_runtime.py --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$PRIVATE_SHORT_RUN" --iterations 2 --warmup-iterations 0 --no-cprofile --verify-training-health
~~~

The profiler's iterations argument is an additional bounded count; it passed
6602 to the training CLI's total-target argument. Outputs are in an independent
private validation directory, outside the formal checkpoint selection root.
The health observer passed three real-history checks, two imagined-history
checks, 20 world-model losses/gradient norms, two actor losses/gradient norms
and 40 critic gradient norms. Observation/history, available losses, gradients
and final parameters were finite. OOM and allocation retry counters were zero.

Two measured update iterations including final logging/checkpoint I/O took
3.3732 seconds (0.5929 iterations/s); Replay refill took 5.9485 seconds
separately. Peak allocated/reserved memory was 11.3896/13.9707 GiB.
Synchronized health observers are enabled and startup is not part of the
update timing: these two iterations establish execution health, not stable
throughput or performance improvement.

Runtime: RTX4090; Python3.12.16, Torch2.11.0+cu128, Newton1.6.1,
Warp1.17.0 and MuJoCo-Warp3.12.0. Existing environment and dependencies were
unchanged. No formal training continuation, policy analysis, termination
adjustment, physics tuning or data rebuilding was performed.
