# G1 formal recovery run and RX-P2 receipt — 2026-12-03

## Authorization and execution plan

The user explicitly authorized a new **from-scratch** G1 Newton recovery run:
2560 environments, 6600 iterations, all other original training parameters
retained. This supersedes the earlier bounded-only restriction for this one
experiment. The stopped historical experiment is not resumed.

1. Fetch main and freeze a verified source export; retain the existing private
   persistent workspace and runtime.
2. Run the original ManagerBased/Trainer through `scripts/train_g1.py` in a
   detached process, recording commands, source/data/runtime identities and logs.
3. Require successful training exit and a finite, valid iteration-6600 checkpoint.
   Then invoke the existing `scripts/run_g1_evaluation.py` with that exact file.
4. Require complete, validated all-40 strict and full_clean reports before
   reporting experiment completion. Preserve any failure and do not evaluate
   a fallback checkpoint.
5. Audit the received RX-P2 snapshot privately; keep missing-resource acceptance
   separate from G1 training and synthetic integration evidence.

## Launch snapshot (not completion)

Frozen source: `189be2ee93c471c11f83d057b8c82ad54230032e` (merged PR20).
Seed 0; one GPU, world size 1; reference training and FK execution.
Original full networks, WM batch 2048 × 10, policy batch 4096, horizon 32,
replay 1000, warmup 64, delayed PD max delay 4, recovery and self-collision
remain enabled. Checkpoints save every 100 iterations; logs every 10.

The detached supervisor survived the initiating SSH session and was observed
reparented to PID 1. Native environment initialization and iteration 10 passed;
logged model/actor/critic losses were finite. This is early operational health,
not convergence, policy quality, or completion of 6600 iterations.

The existing runtime remains Python 3.12.16 / PyTorch 2.11.0+cu128,
Newton 1.6.1 / Warp 1.17.0 / MuJoCo 3.12.0 on RTX 4090.
Exact installed package metadata, environment selection, source manifest,
input hashes and full commands are recorded privately. The initial preflight
failed because this runtime has no pip module; its logs were retained and
package capture was changed to Python's importlib.metadata. No environment
packages, host driver or training parameters were changed.

Automatic evaluation retains the fixed entry's defaults: grouped execution,
batched FK, both profiles, original complete LAFAN1 trajectories. Full-clean
coverage is not tracking success. The new eventual model_6600 is not the
historical household checkpoint and cannot establish a same-weight regression
against it. The historical checkpoint remains unavailable here.

## Private RX-P2 receipt

A private configuration/asset snapshot was received and safely extracted after
rejecting absolute/traversing paths, links and special files. All 39 declared
files passed individual size and SHA256 checks. Exact paths, hashes, private
source, asset contents and the archive stay outside this repository.

The received manifest declares an incomplete asset bundle. An independent
URDF scan confirmed 106 unresolved mesh references across variants, and no
motion NPZ is present. Six Python modules parse; the three URDF variants have
27 moving joints without head, 29 moving joints with head, and 27 moving plus
two fixed neck joints respectively. This is a static inventory only.

The original configuration files are now locally received; the earlier
[availability report](2026-12-03-acceptance-followup.md) describes the state
before this transfer. Missing meshes, matching motion data, asset dependency
closure and native control verification still block real RX-P2 acceptance.
No primitive collision replacements or synthetic motions were substituted.
The existing private receipt records the exact missing paths; the public
[minimum input interfaces](2026-12-03-acceptance-followup.md#minimum-rx-p2-input-package)
and original ManagerBased acceptance gates remain applicable.
