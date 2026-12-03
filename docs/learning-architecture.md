# Learning ownership and compatibility

Baseline: d2ce05cc5ed74855d44fc376650bab6a19636b73. Restructuring is in progress under the approved six-batch plan.

Trainer remains the sole owner of models, optimizers and training counters; ReplayBuffer remains the sole owner of ring storage and sampler caches. RobotSpec and TaskLayout define identity, ordering and dimensions. Constructor defaults are legacy compatibility, not robot inference.

Supported application execution is proprioceptive ManagerBased training, recovery, restore, weight initialization and fixed trajectory evaluation. Historical recurrent/perception model mathematics and PMG/mixed replay helpers are retained for compatibility and mathematical tests, not advertised as native deployment: camera, motion_sharding and rollout_archive implementations are absent. TrainingConfig stays flat and serialized fields remain readable.

Promised imports: learning.models model classes, learning.replay.ReplayBuffer, learning.trainer.Trainer and runtime.configuration build_models/build_g1_models. Trainer train/run_healthcheck/checkpoint/save_checkpoint/load_checkpoint/load_weights and Replay add/sample_windows/sample_starts/clear/close retain signatures and ownership. Saved network state_dict names, insertion order and optimizer parameter ordering remain unchanged.

Frozen comparison tests load the fixed baseline from Git history; CI fetches history. Release-only directories explicitly skip these Git comparisons. No duplicate production model/replay implementation is shipped.
