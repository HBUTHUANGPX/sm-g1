# Supported execution and retained compatibility

The supported deployment is the original ManagerBased G1 environment and Trainer,
with proprioception and all 40 LAFAN1 clips. Training and fixed evaluation commands
remain unchanged. This cleanup changes neither the learning algorithm nor the
checkpoint format, recovery settings or execution defaults.

## Retired incomplete environment

`SuperMimic-ERP-RXP2-v0` and `envs/perception.py` are removed from the public
release. Its required `erp` and `geometry` implementations were not distributed,
so registration did not make it runnable. The historical source and method
fingerprints remain available at commit `53e214ebb32d31e10cfb7f36f4e4dc7e3141c410`;
the contract manifest records retired fingerprints separately. This is an
intentional retirement of an unsupported environment, not a replacement of the
original ManagerBased lifecycle.

## Retained interfaces

- `env_managed`, other old module aliases and the four old CLI paths remain
  compatible. They have documentation/test consumers, so they are not dead code.
- RX-P2 flat configuration and `TrackingSim` remain historical compatibility
  surfaces. Their presence does not claim a runnable public RX-P2 asset bundle.
- `G1Kinematics` reuses the original URDF kinematics implementation. Its RX-P2
  class name is not grounds for deletion.
- Perception configuration fields and shared model/trainer helpers remain to
  preserve serialization and imports. G1 entry points enforce proprioception.
- Reference, grouped, lean and bounded implementations remain regression and
  execution choices, with the existing conservative defaults.

## Unsupported optional branches

The public tree does not ship `camera`, `motion_sharding` or `rollout_archive`.
Consequently recurrent perception, `MotionLib.from_yaml(sharding="group")`, and
`evaluate_tracking(archive_sink=...)` are not supported deployment features.
The normal 40-clip G1 loader and fixed strict/full_clean workflow do not select
these branches. CPU tests of import-path spelling do not validate those features.
No missing private implementation is imported into the public repository.

## Module ownership

Independent joint delay primitives live in `envs/joint_delay.py`, shared by
training and evaluation. The previous `evaluation.joint_delay` location only
reexports the same objects. Native actuator batching remains in
`envs/grouped_actuators.py`; the evaluation wrapper retains its evaluation guard.
