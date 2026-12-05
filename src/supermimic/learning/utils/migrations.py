"""Single checkpoint ingress for historical wire schemas and controller identities.

The sparse original record, including unknown fields and ordering, remains available
for lossless reserialization. Typed settings are transient; no model/RNG is touched.
"""

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass, fields, replace
from types import SimpleNamespace
from typing import Any

import torch

from supermimic.learning.config.runner import RunnerCfg, _owner, _replace_group, update_learning, validate_learning
from supermimic.learning.modules.perception import (
    HEIGHT_SCAN_RESOLUTION,
    HEIGHT_SCAN_SIZE,
    height_scan_shape,
)


@dataclass
class _HistoricalSettings:
    """Paper optimization defaults plus explicit RX-P2 environment settings."""

    self_collisions: bool = True
    newton_velocity_limits: bool = True
    robot_name: str = "rx_p2"
    goal_joint_names: tuple[str, ...] | None = None
    tracked_body_names: tuple[str, ...] | None = None
    num_envs: int = 4096
    iterations: int = 320_000
    buffer_steps: int = 1000
    utd: float = 0.4
    horizon: int = 32
    goal_frames: int = 10
    hist: int = 10
    wm_window: int = 8
    wm_batches: int = 10
    wm_batch: int = 2048
    policy_batch: int = 4096
    lr: float = 2e-4
    lr_scale: float = 1.0
    lr_decay_iters: int = 250_000
    lr_floor: float = 0.03
    gamma: float = 0.99
    gae_lambda: float = 0.95
    action_noise: float = 0.1
    actuator_type: str = "delayed_torque_speed"
    max_delay: int = 4
    # ERP camera range-query implementation.
    raycast_backend: str = "warp"
    # None inherits raycast_backend; set independently to mix camera and height.
    height_raycast_backend: str | None = None
    # "reference" (paper contract, 73-D per frame) or "state_relative" (60-D
    # legacy control arm; must not be used for production training).
    goal_mode: str = "reference"
    # Current Tracking-style feedback; legacy checkpoints explicitly disable it.
    actor_relative_orientation: bool = True
    # "residual" (Reproduced: p' = p + dt*v' + R_h*dp, q' = q + dt*qd' + dq) or
    # "increment" (plain per-step delta; control arm only).
    wm_target_mode: str = "residual"
    term_height: float = 0.20
    term_tilt: float = 0.8
    # Outer training iterations, not physics steps or individual optimizer steps.
    cuda_cache_clear_interval: int = 20
    # Recompute pure imagined forwards instead of retaining every MLP activation.
    actor_recompute: str = "policy"
    recovery_enabled: bool = False
    # Perception is an engineering extension: the paper contract is
    # proprioception plus the reference goal. When disabled, every perception
    # path is skipped and the checkpoint remains a pure-proprioception model.
    perception: bool = False
    perception_arch: str = "recurrent"
    perception_burn_in: int = 16
    perception_latent_dim: int = 64
    # Missing checkpoint fields retain the original yaw-aligned encoder width.
    height_scan_frame: str = "yaw"
    height_scan_size: tuple[float, float] = HEIGHT_SCAN_SIZE
    height_scan_resolution: float = HEIGHT_SCAN_RESOLUTION
    # Clean recurrent ablations; depth weight applies after the 8 m normalization.
    perception_height_weight: float = 1.0
    perception_depth_weight: float = 1.0
    perception_decoder_physics_ratio: float | None = None
    # Legacy latent-prediction checkpoints only. Recurrent losses use fixed
    # per-image metric normalization (1 m height, 8 m ERP, hit BCE).
    perception_latent_weight: float = 1.0
    perception_reconstruction_weight: float = 1.0
    perception_predicted_scan_weight: float = 1.0
    # Recurrent ERP uses an independent clean-height encoder in the critic.
    # The "latent" checkpoint format retains its original depth-latent critic.
    critic_perception: bool = False
    critic_epochs: int = 5
    critic_minibatches: int = 4
    warmup_steps: int = 64
    # Optional historical experiment; normal runs update all networks from step 1.
    wm_only_iters: int = 0
    bound_bootstrap_value: bool = True
    save_every: int = 2000
    log_every: int = 50
    eval_every: int = 4000
    seed: int = 0
    device: str = "cuda:0"
    motion_file: str = ""
    motion_sharding: str = "none"
    motion_scene_file: str = ""
    urdf: str | None = None
    robot_usd: str | None = None
    log_dir: str = ""
    log_project_name: str = "supermimic-rx-p2"
    run_name: str = ""
    smoke: bool = False
    healthcheck: bool = False
    healthcheck_loops: int = 12

    @property
    def height_scan_shape(self) -> tuple[int, int]:
        return height_scan_shape(self.height_scan_size, self.height_scan_resolution)

    @property
    def height_scan_dim(self) -> int:
        nx, ny = self.height_scan_shape
        return nx * ny

    @property
    def effective_height_raycast_backend(self) -> str:
        return self.height_raycast_backend or self.raycast_backend

    def validate(self) -> None:
        if self.motion_sharding not in ("none", "group"):
            raise ValueError("config.motion_sharding must be none or group")
        if self.raycast_backend not in ("warp", "ovrtx"):
            raise ValueError("config.raycast_backend must be warp or ovrtx")
        if self.height_raycast_backend not in (None, "warp", "ovrtx"):
            raise ValueError("config.height_raycast_backend must be warp, ovrtx, or None")
        if not isinstance(self.actor_relative_orientation, bool):
            raise ValueError("config.actor_relative_orientation must be bool")
        if not math.isfinite(self.term_height) or self.term_height <= 0.0:
            raise ValueError("config.term_height must be finite and positive")
        if type(self.cuda_cache_clear_interval) is not int or self.cuda_cache_clear_interval < 0:
            raise ValueError("config.cuda_cache_clear_interval must be a non-negative integer")
        if self.actor_recompute not in ("none", "policy", "full"):
            raise ValueError("config.actor_recompute must be none, policy, or full")
        height_scan_shape(self.height_scan_size, self.height_scan_resolution)
        if (
            tuple(self.height_scan_size) != HEIGHT_SCAN_SIZE or self.height_scan_resolution != HEIGHT_SCAN_RESOLUTION
        ) and not (self.perception and self.perception_arch == "recurrent"):
            raise ValueError("nondefault height_scan geometry requires recurrent perception")
        positive = (
            "num_envs",
            "iterations",
            "buffer_steps",
            "horizon",
            "goal_frames",
            "hist",
            "wm_window",
            "wm_batches",
            "wm_batch",
            "policy_batch",
            "lr_decay_iters",
            "critic_epochs",
            "critic_minibatches",
            "warmup_steps",
            "save_every",
            "log_every",
        )
        for name in positive:
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"config.{name} must be positive")
        if self.wm_only_iters < 0:
            raise ValueError("config.wm_only_iters must be non-negative")
        if not 0.0 < self.utd <= 1.0:
            raise ValueError("config.utd must be in (0, 1]")
        if not math.isfinite(self.lr) or not math.isfinite(self.lr_scale) or self.lr <= 0.0 or self.lr_scale <= 0.0:
            raise ValueError("config.lr and config.lr_scale must be finite and positive")
        if not 0.0 <= self.gamma < 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gamma must be in [0, 1) and gae_lambda in [0, 1]")
        if self.buffer_steps < self.wm_window:
            raise ValueError("config.buffer_steps must cover config.wm_window")
        if self.goal_mode not in ("reference", "state_relative"):
            raise ValueError(f"config.goal_mode must be 'reference' or 'state_relative', got {self.goal_mode!r}")
        if self.wm_target_mode not in ("residual", "increment"):
            raise ValueError(f"config.wm_target_mode must be 'residual' or 'increment', got {self.wm_target_mode!r}")
        if self.healthcheck and self.healthcheck_loops < 10:
            raise ValueError("--healthcheck-loops must be at least 10")
        if self.height_scan_frame not in ("yaw", "world"):
            raise ValueError("height_scan_frame must be yaw or world")
        if self.height_scan_frame == "world" and not (self.perception and self.perception_arch == "recurrent"):
            raise ValueError("world height_scan_frame requires recurrent perception")
        for name in (
            "perception_height_weight",
            "perception_depth_weight",
            "perception_decoder_physics_ratio",
        ):
            value = getattr(self, name)
            if name == "perception_decoder_physics_ratio" and value is None:
                continue
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"config.{name} must be finite and non-negative")
        if (
            self.perception_height_weight != 1.0
            or self.perception_depth_weight != 1.0
            or self.perception_decoder_physics_ratio is not None
        ) and not (self.perception and self.perception_arch == "recurrent"):
            raise ValueError("perception loss ablations require clean recurrent perception")
        if self.perception:
            if self.perception_arch not in ("recurrent", "latent"):
                raise ValueError("unknown perception_arch")
            if self.perception_arch == "recurrent":
                if not self.critic_perception:
                    raise ValueError("recurrent ERP requires a clean-height critic")
                if self.perception_burn_in < 1:
                    raise ValueError("perception_burn_in must be positive")
            if self.perception_latent_dim <= 0:
                raise ValueError("config.perception_latent_dim must be positive")
            weights = (
                self.perception_latent_weight,
                self.perception_reconstruction_weight,
                self.perception_predicted_scan_weight,
            )
            if any(not math.isfinite(value) or value < 0.0 for value in weights):
                raise ValueError("perception loss weights must be finite and non-negative")
            if self.perception_reconstruction_weight <= 0.0:
                # A latent-only objective collapses toward a constant: nothing
                # else pins the 64-D code to terrain geometry.
                raise ValueError(
                    "config.perception_reconstruction_weight must be positive when "
                    "perception is enabled; a latent-only objective collapses"
                )
        elif self.critic_perception:
            raise ValueError("config.critic_perception requires config.perception")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _historical_settings(record):
    """Expand a saved flat record without modifying its sparse wire representation."""

    defaults = _HistoricalSettings().as_dict()
    defaults.update(actor_relative_orientation=False, newton_velocity_limits=False)
    if record.get("perception", False):
        defaults["perception_arch"] = "latent"
    return {**defaults, **record}


def _decode_record(cfg, *, small_model=False):
    original = cfg
    effective = _historical_settings(original)
    result = RunnerCfg()
    for group, bindings in config_bindings(result):
        changes = {name: effective[key] for name, key in bindings.items() if key in effective}
        _replace_group(result, group, changes)
    if small_model:
        result.actor = replace(result.actor, hidden_dims=(64, 64))
        result.world_model = replace(result.world_model, hidden_dims=(64, 64))
    result._original = deepcopy(dict(original))
    return result


def checkpoint_record(runner):

    result = deepcopy(runner._original) if runner._original is not None else _HistoricalSettings().as_dict()
    defaults = RunnerCfg()
    for group, bindings in config_bindings(runner):
        owner = _owner(runner, group)
        for name, key in bindings.items():
            value = getattr(owner, name)
            # Explicit runner schedule/location changes must survive even a sparse record.
            added = not group and key not in result and value != getattr(defaults, name)
            if added or (key in result and result[key] != value):
                result[key] = deepcopy(value)
    return result


def config_bindings(runner):

    flat = {item.name for item in fields(_HistoricalSettings)}
    aliases = {
        "wm_batch_size": "wm_batch",
        "policy_batch_size": "policy_batch",
        "action_noise_std": "action_noise",
        "target_mode": "wm_target_mode",
        "use_relative_orientation": "actor_relative_orientation",
    }
    for group in ("", "algorithm", "replay", "optim", "actor", "world_model"):
        names = (item.name for item in fields(_owner(runner, group)))
        yield (
            group,
            {name: aliases.get(name, name) for name in names if aliases.get(name, name) in flat},
        )


def learning_extension(cfg, record, small_model):
    """Only encode learning fields the historical schema cannot reconstruct."""
    baseline = _decode_record(record, small_model=small_model)
    result = {}
    for group in ("actor", "critic", "world_model", "optim", "replay", "algorithm"):
        owner = _owner(cfg, group)
        defaults = _owner(baseline, group)
        changed = {
            f.name: getattr(owner, f.name)
            for f in fields(owner)
            if f.name != "optim" and getattr(owner, f.name) != getattr(defaults, f.name)
        }
        if changed:
            result[group] = changed
    return {"version": 1, **result} if result else {}


def _saved_learning(snapshot, *, device=None):
    config = snapshot["config"]
    cfg = _decode_record(config, small_model=snapshot.get("provenance", {}).get("small_model", False))
    extension = snapshot.get("learning", {})
    if not isinstance(extension, Mapping):
        raise ValueError("Invalid learning extension")
    if extension:
        if "version" in extension:
            if type(extension["version"]) is not int or extension["version"] != 1:
                raise ValueError("Unsupported learning extension version")
            groups = {k: v for k, v in extension.items() if k != "version"}
            mapped = dict(config_bindings(cfg))
            # Early writers also stored the actor setting under the algorithm group.
            mapped["algorithm"]["actor_relative_orientation"] = "actor_relative_orientation"
            for group, values in groups.items():
                if group not in (
                    "actor",
                    "critic",
                    "world_model",
                    "optim",
                    "replay",
                    "algorithm",
                ) or not isinstance(values, Mapping):
                    raise ValueError(f"Invalid saved learning group {group}")
                for name, key in mapped.get(group, {}).items():
                    if name in values and key in config and values[name] != config[key]:
                        raise ValueError(f"Conflicting saved learning field {key}")
        elif (
            set(extension) == {"actor"}
            and isinstance(extension["actor"], Mapping)
            and set(extension["actor"]) == {"action_limit"}
        ):
            groups = extension
        else:
            raise ValueError("Unknown unversioned learning extension")
        # Early version-one writers could emit both aliases for sparse records.
        actor = groups.get("actor", {})
        algorithm = groups.get("algorithm", {})
        if (
            "use_relative_orientation" in actor
            and "actor_relative_orientation" in algorithm
            and actor["use_relative_orientation"] is algorithm["actor_relative_orientation"]
        ):
            groups = {**groups, "algorithm": {k: v for k, v in algorithm.items() if k != "actor_relative_orientation"}}
        update_learning(cfg, groups)
    if device is not None:
        cfg.device = device
    validate_learning(cfg)
    return cfg


def _controller_identity(name):
    """Keep checkpoint ABI identities stable across package and class moves."""
    old = "mimic_baseline.tasks.supermimic.envs."
    pd = old + "actuators.ResetSafeDelayedPDActuator"
    aliases = {
        "supermimic.envs.actuators.delayed_pd.DelayedPDActuator": pd,
        "supermimic.envs.actuators.DelayedPDActuator": pd,
        old + "actuators.G1DelayedPDActuator": pd,
        old + "grouped_actuators.GroupedDelayedPD": pd,
        "supermimic.envs.grouped_actuators.GroupedDelayedPD": pd,
    }
    for kind in ("ResetSafeDelayedPDActuator", "SuperMimicDelayedPDActuator"):
        stable = old + "actuators." + kind
        for prefix in ("supermimic.envs.actuators.", "supermimic.envs.actuators.delayed_pd."):
            aliases[prefix + kind] = stable
            if kind == "ResetSafeDelayedPDActuator":
                aliases[prefix + "G1DelayedPDActuator"] = stable
    aliases["supermimic.envs.actuators.torque_speed_actuator.DelayedTorqueSpeedPDActuator"] = (
        "mimic_baseline.robots.torque_speed_actuator.DelayedTorqueSpeedPDActuator"
    )
    return aliases.get(name, name)


def _canonical_control(control):
    if control is None:
        return None

    result = deepcopy(control)
    for row in result.get("joint_controller_parameters", []):
        if "controller" in row:
            row["controller"] = _controller_identity(row["controller"])
    return result



def settings_for_record(record, runner):
    settings = _historical_settings(record)
    settings.update(
        hist=runner.algorithm.hist, goal_frames=runner.algorithm.goal_frames,
        goal_mode=runner.algorithm.goal_mode, wm_target_mode=runner.world_model.target_mode,
        recovery_enabled=runner.algorithm.recovery_enabled,
        actor_relative_orientation=runner.actor.use_relative_orientation,
    )
    return settings


class CheckpointPayload(dict):
    """Normalized read result; canonical configuration is separate from the wire."""

    def __init__(self, payload, runner, settings):
        super().__init__(payload)
        self.runner_cfg = runner
        self.settings = settings


def migrate_checkpoint_payload(payload, *, device="cpu"):
    if not isinstance(payload, Mapping):
        raise ValueError("Expected checkpoint mapping")
    record = payload.get("config", {})
    if not isinstance(record, Mapping):
        raise ValueError("Expected checkpoint config mapping")
    result = dict(payload)
    result["config"] = deepcopy(dict(record))
    runner = _saved_learning(result)
    settings = settings_for_record(record, runner)
    if "self_collisions" not in record:
        settings["self_collisions"] = payload.get("provenance", {}).get("backend", "ovphysx") != "newton"
    known = {f.name for f in fields(_HistoricalSettings)}
    _HistoricalSettings(**{k: v for k, v in settings.items() if k in known}).validate()
    contract = payload.get("robot_contract")
    if contract is None:
        from supermimic.contracts.execution import robot_contract
        from supermimic.contracts.layouts import TaskLayout
        from supermimic.robots.registry import get_robot

        name = record.get("robot_name")
        if name in ("g1", "rx_p2") and payload.get("format") == "supermimic-" + name.replace("_", "-") + "-v1":
            spec = get_robot(name).specification(SimpleNamespace(**record))
            layout = TaskLayout(len(spec.joint_names), spec.action_indices, len(spec.tracked_body_names))
            contract = robot_contract(spec, layout)
    if contract is not None:
        contract = deepcopy(contract)
        execution = contract.get("execution", {})
        if "control" in execution:
            execution["control"] = _canonical_control(execution["control"])
        result["robot_contract"] = contract
    # Old single-process writers stored all CUDA generator states as a sequence.
    target = torch.device(device)
    index = target.index if target.type == "cuda" and target.index is not None else 0
    for key in ("rng", "rng_by_rank"):
        values = result.get(key)
        if values is None:
            continue
        states = values if key == "rng_by_rank" and isinstance(values, (list, tuple)) else [values]
        normalized = []
        for state in states:
            if isinstance(state, Mapping):
                state = dict(state)
                cuda = state.get("cuda")
                if isinstance(cuda, (list, tuple)):
                    if index >= len(cuda):
                        raise ValueError("Checkpoint CUDA RNG device is unavailable")
                    state["cuda"] = cuda[index]
            normalized.append(state)
        result[key] = normalized if key == "rng_by_rank" and isinstance(values, (list, tuple)) else normalized[0]
    return CheckpointPayload(result, runner, settings)
