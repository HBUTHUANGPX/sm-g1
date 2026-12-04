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
are earlier evidence. Whole-branch review and PR CI are pending at the time of
this record.
