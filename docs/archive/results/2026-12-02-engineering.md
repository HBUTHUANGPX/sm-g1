# Multi-robot engineering acceptance — 2026-12-02

This phase extends merged PR18 / main `753e191` through the original
ManagerBased environment, managers and Trainer. The native synthetic example
and generic preparation/training/restore/evaluation workflow are implemented.
A second real robot and mature G1 policy regression remain **incomplete** because
their required inputs were unavailable. No formal training was resumed.

## Verified behavior

- Explicit prepare rejects absent, empty, malformed and incompatible input; it
  distinguishes validating normalized data from converting source data.
- One neutral CLI delegates existing runtime composition. Six configuration
  sections separate morphology/control, data, task, algorithm, execution and
  evaluation. Existing G1 commands and all-40 preset remain available.
- Generic evaluation uses the validated catalog count and original unpadded
  endpoints, with the same rollout, metrics, status/report and failure handling.
  Synthetic two-clip jobs complete both profiles; full_clean uses 50/75 steps.
- Checkpoint compatibility includes ordered identity and execution/control
  semantics. Source digests remain provenance, not blanket incompatibility.
  Full resume restores Python RNG as well as existing Torch RNG and optimizers;
  weights initialization starts fresh optimizer/counter state. Replay refill
  remains the original behavior, not a bitwise simulator continuation.
- Independent review found three Important defects: incomplete control
  signatures, grouped delay-buffer assumptions in validation, and missing
  across-profile input identity. Each was reproduced and fixed with regressions.
  No Critical or Minor findings remained from that review/fix pass.

## Native synthetic evidence

The public fixture has five state joints, four non-prefix actions, a fixed
mast servo, and distinct source/URDF/simulator orders. See the executable
[onboarding guide](../../robot-onboarding.md) and [task preset](../../examples/synthetic-task.json).
It uses real Newton simulation and the original Trainer, not a mocked environment.

Four native tests cover both reference/state_relative goals through prepare,
environment check, two training iterations, resume to iteration 3 and both full
trajectory profiles, plus reference/grouped recovery checks. Training restores
optimizer counters 6→9; weights-only initialization separately reaches iteration 1
with three optimizer updates. Parameters remain finite.

The native check reports FK position error 0, rotation error 1.49e-8, clean
native/analytic observation error 0, and action/servo target error 0. Recovery
checks use64 environments and 205 finite steps, observe delay ticks 0–4, and pass
protection and partial-reset invariants. G1 retains its specialized armature and
self-contact assertions. An initial warmup 4 smoke attempt correctly failed the
existing eight-transition sampling requirement; the published preset uses
warmup 16 / buffer 32. No algorithm was changed to accommodate the fixture.

## G1 regression and its limits

Candidate execution code `aa3e40425acf067621045bd184c3626905477eb0` was compared with
main `753e191bb7deefe651c73c2ff5ae07c1bc4240a7`, using the same runtime, data,
configuration and checkpoint SHA256
`b624db0253a59e8b82ea18da6c380e71e1c187c0082d67b3b04a8bad8dd16c9e`.
This is **model_2, an iteration 2 smoke checkpoint**.

All 40 clips were evaluated under protocol 2 strict and full_clean.
Clip identities, endpoints, termination steps/outcomes and coverage match exactly.
Strict coverage is 0/40 on both; full_clean coverage is 40/40 on both.
These counts are not mature policy quality or tracking-success claims.

Tolerances were recorded before comparison: normalized return 1e-5; root XY/Z,
joint and body-position RMSE 1e-3; root/body-orientation RMSE 2e-3 rad.
Both profiles pass. Largest full_clean root-XY difference is
0.0001258936 m and root-rotation difference 0.0002250443 rad;
normalized-return difference is 8.94e-8. The compact JSON records every maximum.
Small floating differences stayed within the declared limits and did not affect
any outcome, so no baseline repeat was needed. This establishes only the stated
smoke-regression tolerance, not universal numerical equivalence.

Six G1 native delay/collision/state-relative tests pass. Sixteen CPU numerical,
gradient and RNG probe fields remain bitwise equal with maximum absolute error 0.
No shared training hot-loop behavior was changed for this phase; no new
performance trial or stable speedup claim is made.

The historical 6600 report records checkpoint SHA256
`c4d4c8188f91c4683464e64bf7ccb5c4c99047386f906950e5e7e4253705cf51`.
The actual checkpoint was not found in the inspected project/private task roots;
similarly named pytest fixtures are not training artifacts. Historical results
were not reused as a new regression. Mature-weight acceptance requires that
checkpoint (or another identified mature checkpoint) and controlled main/candidate
all 40 evaluation.

## Source identity and unavailable inputs

All 40 existing G1 CSVs independently match sizes and remote Git blob identities
at LAFAN1 revision `ce1572906efe6157840e8474d5a0d7aa87481e74`.
Verification manifest SHA256:
`e0c278ed10bf183b4bb34f97b8c3dc0ec2e1ff770f59ed59398007ac3e5a5efb`.
The new `download_lafan1.py --verify-only --data-root PATH` performs this check
without downloading another dataset. Generated asset and normalized-data hashes
are recorded separately from source provenance.

RX-P2's compatibility factory references unavailable `rx_p2` and `rx_p2_head`
native implementations. A legal matching URDF/USD bundle, actuator/servo
calibration and robot-matched motion data were not available in the inspected
task resources. The public description alone cannot establish native acceptance.
No company assets/code were published and no unrelated dataset substituted.

## Fresh-directory environment recipe

The validated environment uses Python 3.12.16, Torch 2.11.0+cu128,
torchvision 0.26.0+cu128, Newton 1.6.1, Warp 1.17.0 and MuJoCo 3.12.0.
Isaac Lab source remains v3.0.0 at
`e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`; its distribution metadata reports
`isaaclab==28.0.0` and `isaaclab-newton==9.1.4`. Source tag and package
version are different identifiers. The RTX 4090 host driver 570.153.02 was not
modified. Torch reports CUDA 12.8; Warp's bundled toolkit is separate.

The tested procedure created an empty venv and installed wheels, then built
editable Isaac Lab packages from the pinned submodule. It did not copy an
installed venv. Large online downloads stalled, so the initial 223 packages were
installed from the existing private uv download cache after verifying every
wheel RECORD hash and size. This is fresh installation from cached packages,
not an independently demonstrated cold-network download. An exact snapshot
initially reproduced six dependency declaration conflicts. Five explicit
version corrections resolve them: NumPy 2.3.5, packaging 23.2, pytest 8.4.2,
usd-exchange 2.3.0 and usd-optimize 1.1.0. The original G1 comparison runtime was
left unchanged. The final [fixed package list](../../runtime-cu128.txt) records
the corrected environment, including retained optional packages.

From a fresh checkout, using an already installed uv 0.13.12:

```bash
# WORKSPACE must name a writable persistent private directory.
export UV_CACHE_DIR="$WORKSPACE/cache/uv"
export UV_PYTHON_INSTALL_DIR="$WORKSPACE/python"
export TMPDIR="$WORKSPACE/tmp"
export XDG_CACHE_HOME="$WORKSPACE/cache"
export CUDA_CACHE_PATH="$WORKSPACE/cache/cuda"
export WARP_CACHE_PATH="$WORKSPACE/cache/warp"
export TORCH_HOME="$WORKSPACE/cache/torch"
export PYTHONPYCACHEPREFIX="$WORKSPACE/cache/pycache"
mkdir -p "$TMPDIR" "$UV_CACHE_DIR"
git submodule update --init IsaacLab
test "$(git -C IsaacLab rev-parse HEAD)" = e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
uv python install 3.12.16
uv venv --python 3.12.16 "$WORKSPACE/runtime"
uv pip install --python "$WORKSPACE/runtime/bin/python" --no-deps \
  --index-strategy unsafe-best-match \
  --index https://download.pytorch.org/whl/cu128 \
  --index https://pypi.nvidia.com --default-index https://pypi.org/simple \
  -r docs/runtime-cu128.txt
for pkg in isaaclab isaaclab_assets isaaclab_contrib isaaclab_experimental \
  isaaclab_newton isaaclab_ov isaaclab_physx isaaclab_ppisp isaaclab_rl \
  isaaclab_tasks isaaclab_tasks_experimental isaaclab_visualizers; do
  uv pip install --python "$WORKSPACE/runtime/bin/python" --no-deps \
    --no-build-isolation -e "IsaacLab/source/$pkg" || exit
done
uv pip check --python "$WORKSPACE/runtime/bin/python"
export PATH="$WORKSPACE/runtime/bin:$PATH"
export PYTHONPATH="$PWD/mimic_baseline/source/mimic_baseline"
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.ones(1, device="cuda"))'
```

A verified offline wheelhouse can replace the index options with
`--no-index --find-links "$WORKSPACE/wheelhouse"`. Keep caches, wheelhouse,
environment, logs and checkpoints outside Git. This recipe retains the cu128
override; a subsequent upstream `uv sync` can restore cu130, as explained in
[Linux deployment](../../linux-cuda128.md). It does not alter the driver or authorize
formal training. Use the native checks before any new bounded run.

## Final checks and delivery boundary

The corrected fresh environment passes **282 source/contract tests**, **4 native
synthetic integration tests**, and **6 G1 native regression tests**.
`uv pip check` validates235 installed distributions:223 pinned wheels and12
editable packages from the pinned Isaac Lab source. Native conversion started
with a new data directory containing only the prepared ground assets. The
environment prefix and all12 editable bindings were independently checked.

The native tests exercise two goal modes, non-prefix actions, fixed servos and
distinct coordinate orders. The source suite retains smaller/larger-than29,
continuous/fixed joints, invalid schema, legacy checkpoints and ordered-contract
regressions. These test categories do not constitute another real robot's
native acceptance.

The initial requested workspace mount was unavailable. The user explicitly
authorized the existing persistent workspace after its mount and permission
audit; all new environments, caches, data, logs and checkpoints stay private.
No shared mount, host driver, other user's directory or private key was changed.

See [machine-readable results](2026-12-02-engineering.json), the
[implementation ledger](../superpowers/plans/2026-12-02-engineering-closure.md),
and [support matrix](../../supported-scope.md).
Full logs and checkpoints remain private. Source checks and publication hygiene
are the PR integration gates; the PR/merge identity is recorded by Git history.
No physical hardware validation, convergence, stable speedup, heterogeneous batch
or shared cross-robot policy is claimed.
