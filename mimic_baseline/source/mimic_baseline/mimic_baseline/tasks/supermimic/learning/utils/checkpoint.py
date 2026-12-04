from __future__ import annotations


import math
import os


import random


from pathlib import Path


from typing import Any


import torch

from ...core.action_bounds import ACTION_LIMIT
from ...core.mdp_serialization import THRESHOLDS, checkpoint_mdp, mdp_extension
from ..config.serialization import historical_settings, saved_learning
from .restore import check_rng, check_tensor, counter
from mimic_baseline.tasks.supermimic.learning.modules.perception import (
    height_scan_shape,
)


def effective_settings(record, runner=None):
    settings = historical_settings(record)
    if runner is not None:
        settings.update(hist=runner.algorithm.hist, goal_frames=runner.algorithm.goal_frames,
                        goal_mode=runner.algorithm.goal_mode, wm_target_mode=runner.world_model.target_mode,
                        recovery_enabled=runner.algorithm.recovery_enabled,
                        actor_relative_orientation=runner.actor.use_relative_orientation)
    return settings


def atomic_checkpoint(path: Path, snapshot) -> None:
    """Evaluate the owner's snapshot once at the original serialization boundary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(snapshot(), temporary)
    os.replace(temporary, path)


class Checkpointer:
    """Serialize learner state and runtime metadata at the runner's save boundary."""

    def __init__(self, algorithm, config, provenance, contract_provider,
                 contract_validator, environment_stats, restore_environment_stats,
                 on_policy_restored=None, runner_cfg=None):
        self.runner_cfg = runner_cfg
        self.algorithm = algorithm
        self.record = config
        self.config = effective_settings(config, runner_cfg)
        self.provenance = provenance
        self.contract_provider = contract_provider
        self.contract_validator = contract_validator
        self.environment_stats = environment_stats
        self.restore_environment_stats = restore_environment_stats
        self.on_policy_restored = on_policy_restored
        self.distributed = algorithm.distributed
        self.device = algorithm.device
        self.sampler = algorithm.sampler

    def checkpoint(
        self,
        iteration: int,
        step_accumulator: float,
        *,
        rank_rng_states: list[dict[str, Any]] | None = None,
        sampler_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.algorithm._check_physics()
        if rank_rng_states is None:
            local_rng = {
                "torch": torch.get_rng_state(),
                "python": random.getstate(),
            }
            if self.device.type == "cuda":
                local_rng["cuda"] = torch.cuda.get_rng_state(self.device).cpu()
            legacy_rng = local_rng
        else:
            legacy_rng = rank_rng_states[0]
        state = self.algorithm.state_dict()
        module_keys = ("policy", "wm", "critic", "opt_policy", "opt_wm", "opt_critic", "perception")
        # The original flat ABI interleaves runner progress with learned state.
        modules = {key: state.pop(key) for key in module_keys if key in state}
        mdp = self.algorithm.mdp.mdp_cfg
        record = self.record.copy()
        for name in THRESHOLDS:
            if name in record:
                record[name] = getattr(mdp.reward, name)
        checkpoint = {
            "robot_contract": self.contract_provider(),
            "format": ("supermimic-" + self.config['robot_name'].replace("_", "-") + "-v1"),
            **modules,
            "iteration": iteration,
            **state,
            "step_accumulator": step_accumulator,
            "config": record,
            "provenance": self.provenance,
            "environment_stats": self.environment_stats()
            if self.config['motion_sharding'] == "none"
            else {},
            # Keep the legacy rank-0 entry for existing checkpoint tooling.
            "rng": legacy_rng,
        }
        extension = mdp_extension(mdp)
        if extension:
            checkpoint["mdp"] = extension
        if self.runner_cfg is not None:
            from ..config.serialization import learning_extension
            extension = learning_extension(self.runner_cfg, self.record, self.provenance.get("small_model", False))
            if extension:
                checkpoint["learning"] = extension
        elif self.algorithm.policy.action_limit != ACTION_LIMIT:
            checkpoint["learning"] = {"actor": {"action_limit": self.algorithm.policy.action_limit}}
        if rank_rng_states is not None:
            checkpoint["rng_by_rank"] = rank_rng_states
        sampler = self.sampler
        if sampler is not None:
            if sampler_state is None and sampler.sharded:
                if sampler.world_size > 1:
                    raise ValueError(
                        "Sharded DDP checkpoints require save_checkpoint on every rank."
                    )
                sampler_state = {
                    "format": "supermimic-mastery-sharded-v1",
                    "world_size": 1,
                    "states_by_rank": [sampler.state_dict()],
                }
            checkpoint["sampler"] = (
                sampler.state_dict() if sampler_state is None else sampler_state
            )
        return checkpoint

    def save_checkpoint(self, path: Path, iteration: int, step_accumulator: float) -> None:
        self.algorithm._check_physics()
        # Every rank participates before rank 0 writes. Do not lose pending
        # evidence from the other ranks or count it once per rank on restore.
        sampler_state = None
        if self.sampler is not None:
            if self.sampler.sharded:
                local_state = {
                    name: value.detach().cpu() if torch.is_tensor(value) else value
                    for name, value in self.sampler.state_dict().items()
                }
                states = (
                    self.distributed.all_gather_objects(local_state)
                    if self.distributed is not None
                    else [local_state]
                )
                sampler_state = {
                    "format": "supermimic-mastery-sharded-v1",
                    "world_size": self.sampler.world_size,
                    "states_by_rank": states,
                }
            else:
                sampler_state = self.sampler.state_dict(distributed=True)
        if self.distributed is not None:
            rank_rng_states = self.distributed.gather_rank_rng_states()
        else:
            rank_rng_states = None
        if self.distributed is not None and not self.distributed.is_main:
            return
        atomic_checkpoint(path, lambda: self.checkpoint(
            iteration, step_accumulator, rank_rng_states=rank_rng_states, sampler_state=sampler_state
        ))

    def _saved_action_limit(self, checkpoint, saved, *, weights_only):
        if self.runner_cfg is None and "version" not in checkpoint.get("learning", {}):
            return saved.actor.action_limit
        current = self.runner_cfg
        if current is None:
            raise ValueError("Structured checkpoint requires structured runner assembly")
        for name in ("actor", "critic", "world_model"):
            if getattr(current, name) != getattr(saved, name):
                raise ValueError(f"Checkpoint {name} configuration differs")
        if not weights_only and (saved.algorithm != current.algorithm or saved.replay != current.replay):
            raise ValueError("Checkpoint optimizer, algorithm or replay configuration differs")
        return saved.actor.action_limit

    def _restore_action_limit(self, limit):
        self.algorithm.policy.action_limit = limit
        if self.on_policy_restored is not None:
            self.on_policy_restored(limit)

    def load_weights(self, path: str | os.PathLike[str]) -> None:
        """Initialize a fresh run without importing optimizer or old motion-catalog state.

        Running normalization belongs to the learned network mapping, so its
        buffers accompany the weights. Replay, RNG, samplers and clocks stay new.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if checkpoint_mdp(checkpoint) != self.algorithm.mdp.mdp_cfg:
            raise ValueError("Checkpoint mdp configuration differs")
        self.contract_validator(checkpoint, weights_only=True)
        if checkpoint.get("format") != (
            "supermimic-" + self.config['robot_name'].replace("_", "-") + "-v1"
        ):
            raise ValueError("--init_weights requires a SuperMimic checkpoint")
        learning = saved_learning(checkpoint)
        saved = effective_settings(checkpoint["config"], learning)
        for name in (
            "hist",
            "goal_frames",
            "goal_mode",
            "wm_target_mode",
            "actor_relative_orientation",
            "recovery_enabled",
            "perception",
            "perception_arch",
            "critic_perception",
            "perception_latent_dim",
            "height_scan_frame",
            "height_scan_resolution",
        ):
            if saved[name] != self.config[name]:
                raise ValueError(f"--init_weights {name} differs from the checkpoint")
        if tuple(saved["height_scan_size"]) != tuple(self.config['height_scan_size']):
            raise ValueError(
                "--init_weights height_scan_size differs from the checkpoint"
            )
        limit = self._saved_action_limit(checkpoint, learning, weights_only=True)
        iteration = counter(checkpoint["iteration"], "iteration")
        self.algorithm.load_state_dict(checkpoint, weights_only=True)
        self._restore_action_limit(limit)
        self.provenance["weights_initialization"] = {
            "checkpoint": str(Path(path).resolve()),
            "source_iteration": iteration,
            "source_newton_velocity_limits": checkpoint["config"].get("newton_velocity_limits", False),
            "target_newton_velocity_limits": self.config['newton_velocity_limits'],
            "normalization": "inherited",
            "training_state": "fresh",
        }

    def load_checkpoint(
        self, path: str | os.PathLike[str], *, restore_rng: bool = True
    ) -> dict[str, Any]:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if checkpoint_mdp(checkpoint) != self.algorithm.mdp.mdp_cfg:
            raise ValueError("Checkpoint mdp configuration differs")
        self.contract_validator(checkpoint, weights_only=False)
        if checkpoint.get("format") != (
            "supermimic-" + self.config['robot_name'].replace("_", "-") + "-v1"
        ):
            raise ValueError(
                f"unsupported SuperMimic checkpoint format: {checkpoint.get('format')!r}"
            )
        learning = saved_learning(checkpoint)
        saved_config = effective_settings(checkpoint["config"], learning)
        if saved_config.get("motion_sharding", "none") != self.config['motion_sharding']:
            raise ValueError(
                "checkpoint motion_sharding differs; full resume requires the same partition mode"
            )
        sampler = self.sampler
        sampler_state = checkpoint.get("sampler")
        if self.config['motion_sharding'] == "group":
            if sampler is None or not sampler.sharded:
                raise ValueError(
                    "Sharded full resume requires a rank-local mastery sampler."
                )
            if (
                not isinstance(sampler_state, dict)
                or sampler_state.get("format") != "supermimic-mastery-sharded-v1"
            ):
                raise ValueError(
                    "Sharded checkpoint must contain sampler states for every rank."
                )
            if sampler_state.get("world_size") != sampler.world_size:
                raise ValueError(
                    "Sharded checkpoint world size differs; full resume requires the same partition."
                )
            states = sampler_state.get("states_by_rank")
            if not isinstance(states, list) or len(states) != sampler.world_size:
                raise ValueError(
                    "Sharded checkpoint is missing rank-local sampler states."
                )
            if any(
                not isinstance(state, dict)
                or state.get("rank") != rank
                or state.get("world_size") != sampler.world_size
                for rank, state in enumerate(states)
            ):
                raise ValueError(
                    "Sharded checkpoint sampler rank/world size identities differ."
                )
            sampler_state = states[sampler.rank]
        saved_size = saved_config["height_scan_size"]
        saved_resolution = saved_config["height_scan_resolution"]
        height_scan_shape(saved_size, saved_resolution)
        if (
            tuple(saved_size) != tuple(self.config['height_scan_size'])
            or saved_resolution != self.config['height_scan_resolution']
        ):
            raise ValueError(
                "checkpoint height_scan geometry differs; changing size/resolution requires a fresh run"
            )
        if saved_config.get("height_scan_frame", "yaw") != self.config['height_scan_frame']:
            raise ValueError(
                "checkpoint height_scan_frame differs; scan semantics and encoder widths require a fresh run"
            )
        if (
            bool(saved_config.get("recovery_enabled", False))
            != self.config['recovery_enabled']
        ):
            raise ValueError(
                "checkpoint recovery_enabled mode differs from this run; full resume requires the same "
                "critic width and optimizer state (cross-mode migration is not supported)"
            )
        if (
            bool(saved_config.get("actor_relative_orientation", False))
            != self.config['actor_relative_orientation']
        ):
            raise ValueError(
                "checkpoint actor_relative_orientation differs; full resume requires matching actor inputs"
            )
        # The perception branch changes the policy and world-model input widths,
        # so a mismatch must be reported as a perception mismatch rather than as
        # a confusing tensor-shape error during load.
        if self.config['perception'] and "perception" not in checkpoint:
            raise ValueError(
                "this run was configured with perception but the checkpoint has "
                "no perception state (it is a pure-proprioception model)"
            )
        if not self.config['perception'] and "perception" in checkpoint:
            raise ValueError(
                "the checkpoint carries a perception branch but this run was "
                "configured without config.perception"
            )
        if (
            self.config['perception']
            and saved_config.get("perception_arch", "latent")
            != self.config['perception_arch']
        ):
            raise ValueError(
                "checkpoint perception_arch does not match config.perception_arch"
            )
        if (
            bool(saved_config.get("critic_perception", False))
            != self.config['critic_perception']
        ):
            raise ValueError(
                "checkpoint critic_perception does not match config.critic_perception"
            )
        if (
            self.config['perception']
            and saved_config.get("perception_latent_dim")
            != self.config['perception_latent_dim']
        ):
            raise ValueError(
                "checkpoint perception_latent_dim does not match config.perception_latent_dim"
            )
        saved_critic_mean = checkpoint["critic"].get("norm.mean")
        if (
            torch.is_tensor(saved_critic_mean)
            and saved_critic_mean.numel() != self.algorithm.critic.norm.mean.numel()
        ):
            raise ValueError(
                f"checkpoint critic input width {saved_critic_mean.numel()} does not match "
                f"Critic({self.algorithm.critic.in_dim}); critic_perception={self.config['critic_perception']}"
            )
        limit = self._saved_action_limit(checkpoint, learning, weights_only=False)
        counter(checkpoint["iteration"], "iteration")
        remainder = float(checkpoint["step_accumulator"])
        if not math.isfinite(remainder) or not 0 <= remainder < 1:
            raise ValueError("Invalid checkpoint fractional collection accumulator")
        stats = checkpoint.get("environment_stats", {})
        if not isinstance(stats, dict):
            raise ValueError("Invalid checkpoint environment_stats")
        current_stats = self.environment_stats()
        for name, value in stats.items():
            if name not in current_stats:
                raise ValueError(f"Unknown checkpoint environment_stats.{name}")
            check_tensor(value, current_stats[name], f"environment_stats.{name}")
        if sampler is not None and sampler_state is not None:
            sampler.validate_state_dict(sampler_state)
        if restore_rng:
            rank = self.distributed.rank if self.distributed is not None else None
            check_rng(checkpoint, self.device, rank)

        # The algorithm checks all module and optimizer payloads before its first write.
        self.algorithm.load_state_dict(checkpoint)
        if sampler is not None:
            if sampler_state is not None:
                sampler.load_state_dict(sampler_state)
            else:
                print("Checkpoint has no mastery sampler state; starting uniform 25-step bins.", flush=True)
        self._restore_action_limit(limit)
        self.restore_environment_stats(stats)
        if restore_rng:
            if self.distributed is not None:
                self.distributed.restore_checkpoint_rng(checkpoint)
            elif checkpoint.get("rng"):
                torch.set_rng_state(checkpoint["rng"]["torch"].cpu())
                if "python" in checkpoint["rng"]:
                    random.setstate(checkpoint["rng"]["python"])
                if (
                    self.device.type == "cuda"
                    and checkpoint["rng"].get("cuda") is not None
                ):
                    cuda_state = checkpoint["rng"]["cuda"]
                    if isinstance(cuda_state, (list, tuple)):
                        index = (
                            self.device.index
                            if self.device.index is not None
                            else torch.cuda.current_device()
                        )
                        cuda_state = cuda_state[index]
                    torch.cuda.set_rng_state(cuda_state.cpu(), device=self.device)
        # Replay tensors are intentionally not checkpointed; train() refills them.
        return checkpoint
