# Final Polish acceptance, 2026-12-04

The original ManagerBased path, runner, replay storage owner, ordered robot
contracts and checkpoint format remain the execution boundaries. See the
[learning architecture](../learning-architecture.md) for the inference API,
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
