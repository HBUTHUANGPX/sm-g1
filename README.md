# SuperMimic

A multi-robot motion-tracking framework on the original Isaac Lab ManagerBased environment. Robot descriptions and task presets share one ModelBasedRunner, SuperMimicAlgorithm, ReplayBuffer, analytic FK and evaluation pipeline. Robots train separate policies; heterogeneous batches and cross-robot shared policies are outside scope.

Gymnasium exposes one parameterized task, `SuperMimic-Tracking-v0`; robot and task configuration select the implementation.

The active package is `src/supermimic/`. G1 uses 29 actions and the 40 G1-retargeted LAFAN1 clips. The public five-joint synthetic example exercises different state/action/data/simulator orders through real Newton training and evaluation. Private RX-P2 asset/control diagnostics exist, but matching real motions are unavailable; real RX-P2 training and tracking evaluation are unverified.

## Install and prepare

Use an isolated environment with Python 3.12 or newer. Install the pinned simulator runtime following [Linux cu128 setup](docs/linux-cuda128.md), then install this package in the same environment:

```bash
git clone --recurse-submodules https://github.com/HBUTHUANGPX/sm-g1.git
cd sm-g1
python -m pip install --no-build-isolation --no-deps -e .
supermimic --help
```

Set `DATA` and `WORKSPACE` to absolute private persistent directories. All commands use the activated runtime; data, environments, logs and weights stay outside Git.

```bash
supermimic assets download --robot g1 --data-root "$DATA"
supermimic assets urdf2mjcf --robot g1 --data-root "$DATA"
supermimic assets mjcf2usd --robot g1 --data-root "$DATA"
supermimic train --robot g1 --mode prepare --data-root "$DATA" --log-dir "$WORKSPACE/prepare"
supermimic train --robot g1 --backend newton --mode check --recovery --num-envs 64 --clip-limit 1 --data-root "$DATA" --log-dir "$WORKSPACE/check"
```

Preparation downloads only the pinned LAFAN1/robot inputs. Explicit normalized motion paths are validated and report zero converted clips; invalid or empty data fails. See [G1 operation](docs/managerbased-g1.md), [robot onboarding](docs/robot-onboarding.md) and [support limits](docs/supported-scope.md).

## Run and evaluate

`supermimic train --mode train` starts training. `--resume` restores models, optimizer/counters/RNG and saved configuration; `--iterations` is the total target. `--init-weights` starts a fresh run from compatible weights. Existing experiments must be preserved.

```bash
supermimic evaluate --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-evaluation" --dry-run
supermimic eval-job --robot g1 --config "$WORKSPACE/evaluation.local.json"
supermimic profile --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-profile" --iterations 10 --warmup-iterations 5 --no-cprofile
```

The [evaluation job](docs/evaluation-job.md) selects a specific or latest numeric checkpoint, runs both protocols, and validates status, hashes and every original trajectory. G1 retains all 40 clips; other presets use their catalog count. Strict completion uses tracking termination. Full-clean endpoint coverage is not tracking success. A bounded profiler run is never a completed full evaluation.

Actuators execute in groups while retaining independent joint delays and reset/RNG behavior. FK/recomputation modes remain available. Historical checkpoints do not silently acquire new Newton physics. Old script/import wrappers are retired; use `supermimic` or `python -m supermimic`.

## Verify and read

```bash
python -m ruff check src tests
pytest -q tests/unit tests/robots
python .github/check_repository.py
python .github/check_index_checkout.py
```

[Architecture](docs/architecture.md), [repository layout](docs/repository-layout.md), [learning ownership](docs/learning-architecture.md) and [engineering acceptance](docs/engineering-acceptance.md) describe the current tree. Native tests live in `tests/gpu` and require the pinned runtime and explicit private resource variables. CPU CI does not establish native behavior or policy quality.

The installed package separates generic geometry (math/), tracking mathematics (tasks/tracking/), robot presets and native environment packages. Thin CLI commands invoke shared runtime workflows; profile and release keep their command names with implementations in cli/dev/. See [architecture](docs/architecture.md) for ownership and [acceptance](docs/engineering-acceptance.md) for current gates.
