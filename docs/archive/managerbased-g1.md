# G1 on the original ManagerBased path

The registered G1 factories compose shared TrackingEnvCfg and the original `supermimic.envs.core.manager_based.SuperMimicRLEnv`. They preserve recovery reset, four probabilistic termination groups/protection, observation history noise and the original learning update order. No alternative Trainer is used.

G1 has 29 state/action joints, state width 73, proprioception 93, reference goal 73 per future frame (730 for ten frames), context 33 and optional orientation feedback 6. Names/order come from `robots/g1/specification.py`; PD gains, action scales, armature and asset construction belong to `robots/g1/asset.py`. The public G1 delayed-PD armature remains 0.03 kg·m²; it is an engineering setting, not motor identification.

## Inputs and preparation

Install the pinned runtime and package using the [README](../../README.md) and [Linux guide](../linux-cuda128.md). Set DATA/WORKSPACE to private absolute persistent paths. Expected DATA:

```text
lafan1_g1/*.csv
g1_description/g1_29dof_rev_1_0.urdf
g1_usd/g1_29dof/g1_29dof.usda
ground/default_ground_plane.usda
```

The preset converts 30 Hz XYZW source CSV into 50 Hz WXYZ named NPZ in `lafan1_manager_npz/`. Source hashes/schema guard reuse; original endpoints remain distinct from training padding. All40 source clips are required by full G1 evaluation.

```bash
supermimic train --robot g1 --mode prepare --data-root "$DATA" --log-dir "$WORKSPACE/prepare"
supermimic train --robot g1 --backend newton --mode check --recovery --num-envs 64 --clip-limit 1 --data-root "$DATA" --log-dir "$WORKSPACE/check"
```

## Bounded integration and restoration

The following is a new isolated execution check, with small batches, not formal training:

```bash
supermimic train --robot g1 --backend newton --mode train --recovery --num-envs 64 --iterations 2 --buffer-steps 64 --warmup-steps 16 --wm-batches 1 --wm-batch 32 --policy-batch 32 --critic-epochs 1 --critic-minibatches 1 --data-root "$DATA" --log-dir "$WORKSPACE/smoke"
supermimic train --robot g1 --mode train --resume "$WORKSPACE/smoke/model_2.pt" --iterations 4 --data-root "$DATA" --log-dir "$WORKSPACE/resume"
```

Iterations are an absolute target. Resume infers saved architecture, backend, controls, recovery and velocity policy and rejects incompatible overrides. It restores optimizers/counters/RNG and refills replay. `--init-weights` is the separate fresh-training operation. Outputs must be new directories outside the original experiment.

Fresh Newton defaults enable the shared pre-integration velocity policy; checkpoints missing the field retain disabled historical physics. Delayed PD is grouped at runtime while delay remains independent per joint/environment; reset synchronization does not advance history. The state-relative goal mode and FK/recomputation choices remain supported.

## Complete evaluation

```bash
supermimic evaluate --robot g1 --checkpoint "$CHECKPOINT" --data-root "$DATA" --output "$WORKSPACE/new-evaluation" --profile both --dry-run
supermimic eval-job --robot g1 --config "$WORKSPACE/evaluation.local.json" --checkpoint "$CHECKPOINT"
```

CPU preflight validates the saved policy, source catalog and files, without creating output or launching simulation. The fixed job evaluates all40 original trajectories under strict/full_clean, validates status and hashes, and writes per-clip/combined reports. See [job configuration](../evaluation-job.md) and [protocols](../evaluation-profiles.md).

The completed new server6600 experiment is [historical evidence](results/2026-12-03-g1-6600-final.md). Its policy-quality results must not be attributed to an unavailable older checkpoint or to this engineering refactor. Current delivery acceptance is in [the engineering checklist](engineering-acceptance.md); formal training, tuning, convergence and hardware validation are outside this task.
