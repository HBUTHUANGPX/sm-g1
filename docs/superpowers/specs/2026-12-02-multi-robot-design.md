# Multi-robot ManagerBased design

Approved direction: the user's architecture request and subsequent instruction to write a plan and execute it continuously.

Keep the original ManagerBased lifecycle and Trainer. Separate immutable robot morphology, task-selected tensor layouts, named runtime bindings and source motion adapters. A robot is not required to control a contiguous prefix of its joints. Shared algorithms must not identify robots by dimensions or root names. Resolve names once outside the hot path. Preserve G1 numerical behavior, model parameter names, delayed-PD random draw order, recovery timing, history noise, original clip endpoints and strict/full_clean evaluation semantics.

Use configuration and composition for robot variations; inheritance for stable environment/FK interfaces. No per-robot Trainer or Replay. Existing G1 commands remain supported. The generic contract initially supports floating-base tree robots with revolute/continuous/fixed joints; unsupported joints and missing recovery roles fail explicitly. No new simulation backend, perception feature, TN or formal training. Do not publish private assets or machine details.

Alternatives rejected: expanding robot-name branches; copying environment/Trainer per robot. Selected: shared implementations consuming explicit contracts, with thin robot/task presets. Robot dimensions alone do not determine task inputs: selected goal joints, tracked bodies, history and randomization schema also matter.

Compatibility: historical G1 checkpoints use an explicit legacy schema adapter; new checkpoints record ordered robot/task schema and reject same-sized incompatible mappings. Preserve original model state_dict keys. Synthetic robots verify structural generality, not physical policy quality for a second real robot.

Acceptance: original tests plus non-29 joint dimensions, non-prefix actions, independently permuted source/simulation joints, changed tracked-body counts, malformed names, cache identities and checkpoint mismatches. Native G1 checkpoint resume, bounded Newton 2560-env training health, both full-length 40-clip evaluation profiles, and comparable execution/memory checks. No algorithm/convergence claim from short validation.
