# LAFAN1 G1 5000-Iteration Benchmark: `sm-g1` vs. BlinkMimic vs. NablaMimic

Comprehensive single-GPU (RTX 4090) benchmark comparing **`sm-g1`** (IsaacLab + Newton + World Model), **BlinkMimic** (`mjlab`/MuJoCo Warp + World Model), and **NablaMimic** (`NablaEngine` differentiable physics) on the same **40-clip Unitree G1 LAFAN1** dataset for **5,000 iterations / updates**, together with controlled ablations isolating every source of runtime and reward gap.

---

## Executive Summary

- **Throughput parity with BlinkMimic**: On 1× RTX 4090 (`4096 envs`), `sm-g1` runs at **`137–141 ms/iter`** (**11.6–11.9 min** for 5,000 iters), within **`~18–22 ms/iter`** (~2 min total) of `BlinkMimic` (**`119–122 ms/iter`**, 9.9–11.4 min), while running inside full IsaacLab + Newton.
- **Zero-overhead delay & recovery in runtime**: After `GroupedDelayedPD` vectorization and two-stage `collect_graph` capture, enabling 29-joint independent action delay (`0–20 ms`) and `--recovery` adds **~0 ms/iter** (`139.6` vs `140.9 ms/iter`).
- **Convergence parity under matched conditions**: When aligned with `BlinkMimic` (`--max-delay 0 --no-recovery --pi-ref-skip`, `term_height=0.25`, 4× LR boost), `sm-g1` achieves **`40/40 (100.0%)` strict pass rate** and **`0.846` normalized return** in **11.9 min** — matching `BlinkMimic` aligned (`39/40 = 97.5%`, `0.855` normalized return, 9.9 min).
- **Production default (`+delay +recovery`)**: Adding `--pi-ref-skip` lifts `sm-g1` default strict pass rate from **`15/40 (37.5%)` → `19/40 (47.5%)`** at 5,000 iters with zero runtime overhead (`137.1 ms/iter`).

---

## Training Curves (Iteration & Wall-Clock Time)

![Mean Training Reward vs. Iteration and Wall-Clock Time](assets/lafan1-g1-5000-curves.png)

> **Metric alignment**: The y-axis plots normalized per-step mean tracking reward (`[0, 1]` scale): `Train/reward` for `sm-g1`, `sim_rew` for `BlinkMimic`, and `rew_mean` for `NablaMimic` (faint line: raw 10-update log; solid line: EMA-smoothed). The right panel uses post-compile steady wall-clock training time on a single RTX 4090.

---

## Experimental Setup

| Item | Specification |
|---|---|
| **Dataset** | Unitree G1-retargeted LAFAN1 (40 clips, 441,120 frames, 50 Hz) |
| **Hardware** | Single NVIDIA RTX 4090 (48 GB), CUDA 12.8 |
| **Budget** | 5,000 iterations (`sm-g1`, `BlinkMimic`) / 5,000 updates (`NablaMimic`) |
| **Control / Physics** | 50 Hz control (`dt = 0.02 s`), 4 × 5 ms physics substeps |
| **Evaluation** | Deterministic rollout of all 40 clips from frame 0 (`strict` profile for `sm-g1`, `tools/eval_metrics.py` for `BlinkMimic`, `nablapo-eval` on `NablaEngine` for `NablaMimic`) |

---

## Complete 5000-Iteration Benchmark Results

| Configuration | Backend & Paradigm | Delay / Recov / eprobe | `term_height` | Steady Speed | 5000-Iter Time | Final Train Reward | Final WM Loss | Train `term` | Eval Pass (40 clips) | Eval `norm_ret` | Body Pos (cm) | Body Ori (°) | Joint (°) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BlinkMimic default** (`PRESET[main]`) | `mjlab`/Warp + WM (8-step) | No / No / Yes (+contact, +fail_reset) | 0.25 | 122.3 ms/it | 11.39 min | 0.8434 | 0.0825 | 0.002320 | **40 / 40 (100%)** | 0.862 | 3.34 | 6.74 | 3.94 |
| **BlinkMimic no-eprobe** | `mjlab`/Warp + WM (8-step) | No / No / No (+contact, +fail_reset) | 0.25 | 119.3 ms/it | 9.94 min | 0.8267 | 0.1204 | 0.003589 | **40 / 40 (100%)** | 0.867 | 3.26 | 6.70 | 4.13 |
| **BlinkMimic aligned** | `mjlab`/Warp + WM (8-step) | No / No / No (0 contact/fail_reset) | 0.25 | **118.7 ms/it** | **9.90 min** | **0.8454** | 0.2214 | 0.001070 | 39 / 40 (97.5%) | 0.855 | **3.20** | **6.46** | **3.81** |
| **`sm-g1` aligned + `--pi-ref-skip`** | IsaacLab/Newton + WM (8-step) | No / No / No | 0.25 | 140.6 ms/it | 11.94 min | 0.7899 | 24.17 | **0.000046** | **40 / 40 (100%)** | **0.8461** | 3.78 | 7.15 | 5.55 |
| **`sm-g1` aligned** (no `ref_skip`) | IsaacLab/Newton + WM (8-step) | No / No / No | 0.25 | 140.7 ms/it | 11.94 min | 0.7754 | **23.83** | 0.000093 | 36 / 40 (90.0%) | 0.8112 | 4.25 | 8.75 | 6.73 |
| **`sm-g1` no-delay/no-recov** | IsaacLab/Newton + WM (8-step) | No / No / No | 0.20 | 140.9 ms/it | 12.87 min | 0.7374 | 31.37 | 0.000168 | 37 / 40 (92.5%) | 0.7969 | 4.75 | 11.23 | 7.87 |
| **`sm-g1` default + `--pi-ref-skip`** | IsaacLab/Newton + WM (8-step) | **0–20 ms / Yes** / No | 0.20 | **137.1 ms/it** | **11.64 min** | 0.7369 | 73.47 | 0.000523 | 19 / 40 (47.5%) | 0.5316 | 3.80 | 9.49 | 6.38 |
| **`sm-g1` default** (`main`) | IsaacLab/Newton + WM (8-step) | **0–20 ms / Yes** / No | 0.20 | 139.6 ms/it | 11.86 min | 0.7257 | 69.10 | 0.000675 | 15 / 40 (37.5%) | 0.5432 | 3.84 | 10.10 | 7.09 |
| **NablaMimic** (`lafan1_tracking`) | `NablaEngine` Diff-Phys (64-step) | No / No / Yes | 0.25 | 346.7 ms/up | 29.38 min | 0.8323 | — | **0.000023** | **40 / 40 (100%)** | **0.9143** | — | — | — |

> Note: Each `NablaMimic` update rolls out `2048 × 64 = 131,072` env steps through differentiable physics (~378k env steps/s), vs. `4096 × 1 = 4,096` env steps/iter (~29–34k env steps/s) for `sm-g1` and `BlinkMimic`.

---

## Root-Cause Attribution

### 1. What Affects Per-Iteration Runtime Speed?

`sm-g1` (`~137–141 ms/iter`: `collect ~35 ms / wm ~23 ms / ac ~78 ms`) is only **`~18–22 ms/iter`** slower than `BlinkMimic` (`~119–122 ms/iter`):

- **Primary source (~20 ms/iter)**: Inherent overhead of IsaacLab `ManagerBasedRLEnv` + Newton 4-substep collection (two-stage `collect_graph`) and general multi-robot `TaskLayout` abstractions compared to `mjlab` single-graph collection.
- **Confirmed non-bottlenecks (~0 ms/iter)**:
  - **29-joint independent Action Delay (`0–20 ms`) + `--recovery`**: Vectorized `GroupedDelayedPD` and graph-safe `masked_reset` eliminate host syncs (`139.6` vs `140.9 ms/iter`).
  - **`--cot-clip 3.0` and `--pi-ref-skip`**: Zero runtime overhead (often 1–2 ms/iter faster due to fewer fall resets).

### 2. What Affects Reward, Convergence, and Eval Pass Rate?

Decomposing the progression from `sm-g1 default` (`15/40`, `norm_ret 0.543`) to `sm-g1 aligned + --pi-ref-skip` (`40/40`, `norm_ret 0.846`):

| Factor | Eval Impact (`pass` / `norm_ret`) | Training Impact | Underlying Mechanism |
|---|---|---|---|
| **1. 29-joint independent delay (`0–20 ms`) + `--recovery`** | **Largest**: `-55%` pass rate (`92.5% → 37.5%`), `-0.254` `norm_ret` | WM loss **2.2× higher** (`31.4 → 69.1`), fall rate **4× higher** | Per-joint delay buffers are unobserved hidden state for the single-step World Model (POMDP irreducible error), and fall recovery increases task complexity — a deliberate sim-to-real trade-off. |
| **2. Missing `--pi-ref-skip`** | **Second largest**: `-10%` pass rate (`40/40 → 36/40` aligned; `19/40 → 15/40` default), `-0.035` `norm_ret` | ~1,000-iter slower cold start (0–300 iter dip to `0.20`) | Without skip-connecting `(q_ref(t+1) - q0) / alpha` directly to the policy output, the actor must learn reference joint poses from scratch before learning dynamics corrections, feeding early rollouts with falls. |
| **3. Stricter `term_height` (`0.20` vs `0.25`)** | `-0.014` `norm_ret` (`0.811 → 0.797`), worse Pos/Ori/Joint errors | `-0.038` `Train/reward` (`0.775 → 0.737`), higher WM loss | 20 cm termination is 25% stricter than `BlinkMimic`/`NablaMimic` (25 cm), cutting off borderline recovery trajectories earlier. |
| **4. Reset sampler (`MasterySampler` vs uniform)** | No negative Eval impact (`0.846` vs `0.855`) | Apparent `-0.055` lower `Train/reward` (`0.790` vs Eval `0.846`) | `MasterySampler` concentrates training resets on the hardest low-mastery bins, lowering training mean reward relative to full-clip evaluation. |
| **5. Physics engine (Newton vs MuJoCo Warp)** | Remaining `~0.009` `norm_ret` gap (`0.846` vs `0.855`) and `~0.58 cm` body pos gap | Minor | Contact solver and 7-capsule foot geometry differences between Newton and `mjlab`/MuJoCo Warp. |

---

## Reproducing the `sm-g1` Runs

```bash
# 1. Production default (29-joint 0-20ms delay + recovery + cot-clip 3.0) + ref-skip
supermimic train \
  --mode train --robot g1 --num-envs 4096 --backend newton \
  --recovery --pi-ref-skip \
  --data-root "$DATA" --iterations 5000 --log-every 50 --save-every 2500 \
  --log-dir "$WORKSPACE/sm_g1_default_refskip"

# 2. BlinkMimic-aligned control (0 delay, no recovery, term_height=0.25, 4x LR, ref-skip)
#    where term_h025.json contains: {"mdp": {"reward": {"term_height": 0.25}}}
supermimic train \
  --config term_h025.json \
  --mode train --robot g1 --num-envs 4096 --backend newton \
  --no-recovery --max-delay 0 --pi-ref-skip \
  --pi-lr-mult 4.0 --lr-decay-ret 0.75 --lr-decay-len 300 --lr-decay-by 1400 \
  --data-root "$DATA" --iterations 5000 --log-every 50 --save-every 2500 \
  --log-dir "$WORKSPACE/sm_g1_aligned_refskip"
```
