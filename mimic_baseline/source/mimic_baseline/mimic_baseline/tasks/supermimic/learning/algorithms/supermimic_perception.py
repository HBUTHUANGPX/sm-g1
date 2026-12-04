"""Optional sensor conditioning and generated-reference handling."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from typing import Any

import torch
from torch import nn

from ..modules.perception import (CLEAN_DEPTH_CLIP_M, DEPTH_SHAPE, HEIGHT_SCAN_DIM,
                                  HEIGHT_SCAN_SIZE, HEIGHT_SCAN_RESOLUTION, height_scan_orientation)
from ..modules.perception.losses import cap_decoder_physics_gradients
from ..utils.tensor import _valid_depth
from ..env.vec_env import PlannedReferenceEnv
from .supermimic import SuperMimicAlgorithm


@dataclass(frozen=True)
class PerceptionCfg:
    perception: bool
    perception_arch: str
    perception_latent_dim: int
    critic_perception: bool
    height_scan_dim: int
    height_scan_size: tuple[float, float]
    height_scan_resolution: float
    height_scan_frame: str
    perception_height_weight: float
    perception_depth_weight: float
    perception_decoder_physics_ratio: float | None
    perception_latent_weight: float
    perception_reconstruction_weight: float
    perception_predicted_scan_weight: float

    @classmethod
    def from_legacy(cls, cfg):
        return cls(**{column.name: getattr(cfg, column.name) for column in fields(cls)})


@dataclass
class ImaginedSensors:
    latent: torch.Tensor | None = None
    scan: torch.Tensor | None = None
    hit: torch.Tensor | None = None
    depth: torch.Tensor | None = None
    hidden: torch.Tensor | None = None
    camera_state: Any = None
    capture_rows: tuple = ()
    start_step: torch.Tensor | None = None
    history: list = field(default_factory=list)


class PerceptionSuperMimicAlgorithm(SuperMimicAlgorithm):
    LATENT_ERROR_FLOOR = 5e-2

    def __init__(self, *args, perception_cfg, perception, sensor_env, pmg=None,
                 planned_reference_env: PlannedReferenceEnv | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sensor_cfg = cfg = perception_cfg
        self.sensor_env = env = sensor_env
        self.pmg = pmg
        self.planned_reference_env = planned_reference_env
        if pmg is not None and planned_reference_env is None:
            raise ValueError("PMG requires a planned-reference environment")
        world_model, policy, critic, buffer = self.wm, self.policy, self.critic, self.buffer
        self.recurrent = cfg.perception and cfg.perception_arch == "recurrent"
        self._perception_loss_metrics = {}
        if self.recurrent:
            ratio = cfg.perception_decoder_physics_ratio
            # Upload fixed run settings once; rollout logs reuse these GPU views.
            settings = torch.tensor(
                [
                    cfg.perception_height_weight,
                    cfg.perception_depth_weight,
                    ratio is not None,
                    0.0 if ratio is None else ratio,
                ],
                dtype=torch.float32,
                device=self.device,
            )
            self._perception_loss_metrics = dict(
                zip(
                    (
                        "Perception/height_weight",
                        "Perception/depth_weight",
                        "Perception/decoder_physics_cap_enabled",
                        "Perception/decoder_physics_ratio",
                    ),
                    settings.unbind(),
                    strict=True,
                )
            )
        if cfg.perception:
            if perception is None:
                raise ValueError("config.perception requires a perception module")
            model_latent_dim = (
                world_model.driver_dim if self.recurrent else world_model.latent_dim
            )
            if model_latent_dim != cfg.perception_latent_dim:
                raise ValueError(
                    f"world model perception width {model_latent_dim} does not match "
                    f"config.perception_latent_dim {cfg.perception_latent_dim}"
                )
            if getattr(policy, "perception_dim", 0) != cfg.perception_latent_dim:
                raise ValueError(
                    f"policy perception_dim {getattr(policy, 'perception_dim', 0)} "
                    f"does not match config.perception_latent_dim "
                    f"{cfg.perception_latent_dim}"
                )
            if not getattr(buffer, "perception", False):
                raise ValueError(
                    "perception training requires a replay buffer allocated with "
                    "perception=True"
                )
            if getattr(perception, "latent_dim", None) != cfg.perception_latent_dim:
                raise ValueError(
                    f"perception latent_dim {getattr(perception, 'latent_dim', None)} "
                    f"does not match config.perception_latent_dim "
                    f"{cfg.perception_latent_dim}"
                )
            # The encoder/decoder stay in the world-model optimizer: they are
            # trained end to end with it, so one gradient clip and one learning
            # rate schedule cover the whole perception-conditioned predictor.
            self.opt_wm.add_param_group({"params": list(perception.parameters())})
        elif perception is not None:
            raise ValueError(
                "a perception module was supplied but config.perception is False"
            )
        self.perception = perception
        if self.recurrent:
            world_frame = cfg.height_scan_frame == "world"
            if (
                getattr(perception, "world_frame", False) != world_frame
                or getattr(critic, "world_frame", False) != world_frame
            ):
                raise ValueError(
                    "WM and critic height encoders must match config.height_scan_frame"
                )
            for name, owner in (
                ("perception", perception),
                ("critic", critic),
                ("buffer", buffer),
            ):
                if getattr(owner, "scan_dim", HEIGHT_SCAN_DIM) != cfg.height_scan_dim:
                    raise ValueError(
                        f"{name}.scan_dim must match config.height_scan_dim"
                    )
            env_cfg = getattr(env, "cfg", None)
            if env_cfg is not None and (
                tuple(getattr(env_cfg, "height_scan_size", HEIGHT_SCAN_SIZE))
                != tuple(cfg.height_scan_size)
                or getattr(env_cfg, "height_scan_resolution", HEIGHT_SCAN_RESOLUTION)
                != cfg.height_scan_resolution
            ):
                raise ValueError(
                    "environment height_scan geometry must match training config"
                )
        self.camera = None
        self.camera_geometry = None
        if self.recurrent:
            self.camera = getattr(env, "camera_transport", None)
            if self.camera is None:
                raise ValueError("recurrent imagination requires an injected camera_transport")
            if self.camera.stereo_mode != "off":
                self.camera_geometry = env.camera_geometry
        if cfg.perception and not self.recurrent:
            self._floor = torch.cat(
                (
                    self._floor,
                    torch.full(
                        (cfg.perception_latent_dim,),
                        self.LATENT_ERROR_FLOOR,
                        dtype=torch.float32,
                        device=self.device,
                    ),
                )
            )

    def state_dict(self):
        result = super().state_dict()
        if self.perception is not None:
            result["perception"] = self.perception.state_dict()
        return result

    def _checkpoint_modules(self):
        models = super()._checkpoint_modules()
        if self.perception is not None:
            models["perception"] = self.perception
        return models

    @contextmanager
    def _prepare_reference(self, state):
        if self.pmg is None:
            yield None
            return
        orientation_before_replan = None
        if bool(getattr(self.policy, "relative_orientation_dim", 0)):
            assert self.planned_reference_env is not None
            orientation_before_replan = self._relative_orientation(
                state, self.planned_reference_env.reference_batch()
            )
        with self.profiler.record("pmg_prepare_per_control_step"):
            self.pmg.prepare(self._obs_history, state)
        try:
            yield orientation_before_replan, self.pmg.decision_context()
        finally:
            self.pmg.release_decision_context()

    def _reference_metrics(self, plan_ids, reference):
        if self.pmg is None:
            return
        q = reference.now.q[:, list(self.mdp.layout.action_indices)]
        excess = torch.maximum(
            torch.relu(
                q
                - self.mdp.kin.q_hi[
                    list(self.mdp.layout.action_indices)
                ]
            ),
            torch.relu(
                self.mdp.kin.q_lo[list(self.mdp.layout.action_indices)]
                - q
            ),
        )
        generated = plan_ids < 0
        self.logger.accumulate(
            {
                "PMG/reference_joint_limit_frame_fraction": (
                    (excess.gt(1e-4).any(-1) & generated).sum()
                    / generated.sum().clamp_min(1)
                ),
                "PMG/reference_joint_limit_max_rad": torch.where(
                    generated[:, None], excess, 0.0
                ).amax(),
            }
        )

    def _adjust_orientation(self, observation, state, reference, decision):
        if self.pmg is None:
            return observation
        delta = self._relative_orientation(state, reference) - decision[0]
        return torch.where(self.pmg.enabled[:, None], observation + delta, observation)

    def _record_transition(self, action, plan_ids, decision):
        if self.pmg is None:
            return super()._record_transition(action, plan_ids, decision)
        plan_ids = plan_ids.clone()
        self.reference.retain(plan_ids)
        try:
            executed = self.env.step(action)
            self._check_physics()
            executed["policy_obs"] = self._obs_history[:, -1]
            executed.update(decision[1])
            self.buffer.add(executed)
            return executed
        finally:
            self.reference.release(plan_ids)

    def _collection_input(self):
        if self.perception is None:
            return None, None
        perception_frame = self.sensor_env.perception()
        latent = (
            self.policy.encode_perception(perception_frame["depth"])
            if self.recurrent
            else self._encode_perception(perception_frame)
        )
        self._update_running_norms(
            (self.policy.perception_norm,), (latent,)
        )
        return perception_frame["depth"] if self.recurrent else latent, latent

    def _endpoint_features(self, state0, state1, executed, latent):
        latent1 = None
        if self.recurrent:
            latent = self._encode_clean_perception(
                state0,
                executed["scan"],
                executed["hit"],
                executed["clean_depth"],
            )
        elif self.perception is not None:
            # step() may already have reset the environment. Only
            # its explicit endpoint belongs to the physical s1.
            latent1 = self._encode_perception({"depth": executed["depth1"]})
        target = (self.wm.targets(state0, state1) if self.recurrent
                  else self.wm.targets(state0, state1, latent, latent1))
        return latent, target

    def _wm_modules(self):
        return (self.wm, self.perception) if self.perception is not None else (self.wm,)

    def _critic_conditioning(self, state, latent):
        parts = []
        if self.recurrent:
            scan, hit = latent
            parts.extend((scan, hit.to(scan.dtype)))
            if self.critic.world_frame:
                parts.append(height_scan_orientation(state[1]))
        elif self.sensor_cfg.critic_perception:
            if latent is None or latent.shape[-1] != self.sensor_cfg.perception_latent_dim:
                raise ValueError(
                    "critic_perception requires a latent with width "
                    f"{self.sensor_cfg.perception_latent_dim}"
                )
            parts.append(latent)
        return parts

    def _imagination_model(self):
        if self.recurrent:
            return self._clean_prediction, {"context_fn": lambda: (torch.device(self.device), torch.device(self.device))}
        return super()._imagination_model()

    def _imagination_context(self, seed):
        ctx = ImaginedSensors(start_step=seed["ep_step"])
        if self.recurrent:
            ctx.hidden = self._burnin_hidden(seed["burnin"])
            ctx.scan, ctx.hit = seed["scan"].float(), seed["hit"]
            ctx.depth = seed["clean_depth"].float()
            ctx.camera_state = self.camera.seed(seed["camera_frames"].float(), seed["camera_lag"].long())
            ctx.latent = self.camera.read(ctx.camera_state)
            ctx.history.append((ctx.scan, ctx.hit))
            ctx.capture_rows = tuple(((ctx.start_step + offset) % self.camera.capture_steps == 0).nonzero().flatten()
                                     for offset in range(self.camera.capture_steps))
        elif self.perception is not None:
            with torch.no_grad():
                ctx.latent = self.perception.encode(seed["depth"], _valid_depth(seed["depth"]))
            if self.sensor_cfg.critic_perception:
                ctx.history.append(ctx.latent)
        return ctx

    def _actor_context(self, context):
        return context.latent

    def _critic_context(self, context, *, history=False):
        if self.recurrent:
            if history:
                return tuple(torch.stack([item[i] for item in context.history]).flatten(0, 1) for i in range(2))
            return context.scan, context.hit
        if history:
            return torch.stack(context.history).flatten(0, 1) if context.history else None
        return context.latent

    def _advance_imagination(self, model_step, state, action, previous, xi, ctx, step, reference):
        if self.recurrent:
            state, ctx.hidden, ctx.scan, logits, ctx.depth = model_step(
                state, action, previous, xi, ctx.scan, ctx.hit, ctx.depth, ctx.hidden)
            ctx.hit = logits.sigmoid()
            ctx.camera_state, ctx.latent = self.camera.advance(
                ctx.camera_state, ctx.depth, ctx.start_step + step + 1,
                capture_ids=ctx.capture_rows[(step + 1) % self.camera.capture_steps],
                occlusion_query=lambda clean, ids: self.camera_geometry.visibility(
                    tuple(value[ids] for value in state), motion_ids=reference.scene_id[ids]),
            )
            ctx.history.append((ctx.scan, ctx.hit))
        elif self.perception is not None:
            state, ctx.latent = model_step(state, action, previous, xi, ctx.latent)
            if self.sensor_cfg.critic_perception:
                ctx.history.append(ctx.latent)
        else:
            state = model_step(state, action, previous, xi)
        return state

    def _critic_normalization_features(self, features):
        return self.critic.normalization_features(features) if self.recurrent else features

    def _initial_world_context(self, sample):
        return self._latent_at(sample, 0) if self.perception is not None else None

    def _predict_world_step(self, state, sample, step, context):
        if self.perception is None:
            return super()._predict_world_step(state, sample, step, context)
        return self.wm.step(state, sample["a"][:, step], sample["a_prev"][:, step],
                            self.normalize_xi(sample["xi"][:, step]), context)

    def _world_context_error(self, sample, step, latent, std, mask, losses, latent_errors):
        if self.perception is None:
            return
        latent_std = std[..., self.layout.state_dim:]
        # Encode the pre-reset endpoint with current weights. The
        # detached target does not pull the encoder toward predictions.
        with torch.no_grad():
            target_latent = self._latent_at(sample, step, next_state=True)
        latent_error = latent - target_latent
        losses.append(
            latent_error.square()
            .mean(-1)
            .mul(self.sensor_cfg.perception_latent_weight)
            .mul(mask)
            .sum()
        )
        latent_errors.append(
            (latent_error / latent_std).square().mean(-1).mul(mask).sum()
        )

    def _finish_world_context(self, sample, window, latent, losses):
        if self.perception is None:
            return {}
        # Two reconstruction terms, each evaluated once per window:
        #
        # * the recorded first frame pins the encoder's latent to terrain
        #   geometry, which is what stops a latent-only objective from
        #   collapsing toward a constant;
        # * the rolled-out last latent is decoded to the scan at t+k, so the
        #   predictor is also scored on the metric quantity the actor will
        #   effectively see during imagination.
        first_mask = sample["mask"][:, 0]
        losses.append(
            self._reconstruction_loss(
                self._latent_at(sample, 0), sample, 0, first_mask
            )
        )
        scan_metrics = self._scan_metrics(
            latent,
            sample,
            window - 1,
            sample["mask"][:, window - 1],
            next_state=True,
        )
        losses.append(
            scan_metrics.pop("Perception/predicted_sse")
            * self.sensor_cfg.perception_predicted_scan_weight
        )
        return scan_metrics

    def _world_model_rollout(self, sample, window):
        if self.recurrent:
            return self._clean_world_model_rollout(sample, window)
        return super()._world_model_rollout(sample, window)

    def _world_metrics(self, rollout, sample, gradient_metrics):
        metrics = {**rollout["scan_metrics"], **gradient_metrics}
        if rollout["latent_errors"]:
            metrics["Perception/latent_normalized_rmse"] = torch.sqrt(
                torch.stack(rollout["latent_errors"]).sum() / sample["mask"].sum().clamp_min(1)
            ).detach()
        return metrics

    def _before_world_backward(self, rollout, batch):
        cap_ratio = self.sensor_cfg.perception_decoder_physics_ratio if self.recurrent else None
        if cap_ratio is None:
            return None
        decoders = {
            "height": self.perception.height_decoder,
            "depth": self.perception.depth_decoder,
        }
        # Directly compute the smaller reconstruction contribution;
        # total-minus-physics would erase it when physics dominates.
        reconstruction_gradients = torch.autograd.grad(
            rollout["reconstruction_loss"] / batch,
            tuple(
                p for module in decoders.values() for p in module.parameters()
            ),
            retain_graph=True,
            allow_unused=True,
        )
        return decoders, reconstruction_gradients, cap_ratio

    def _after_world_backward(self, context):
        if context is None:
            return {}
        return cap_decoder_physics_gradients(*context, distributed=self.distributed)

    def _diagnose_sample(self, sample, wanted, horizons):
        if not self.recurrent:
            return super()._diagnose_sample(sample, wanted, horizons)
        metrics = {}
        with torch.no_grad():
            rollout = self._clean_world_model_rollout(sample, wanted)
        for horizon in horizons:
            if horizon <= wanted:
                count = sample["mask"][:, horizon - 1].sum().clamp_min(1)
                metrics[f"Model/physical_rmse_{horizon}"] = (
                    rollout["physical_errors"][horizon - 1] / count
                ).sqrt()
                metrics[f"Model/running_std_normalized_rmse_{horizon}"] = (
                    rollout["normalized_errors"][horizon - 1] / count
                ).sqrt()
        metrics.update(
            {
                f"{name}_horizon_{wanted}": value
                for name, value in rollout["scan_metrics"].items()
                if name.startswith("Perception/")
            }
        )
        return metrics

    def _encode_perception(self, observation: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode one batch of raw depth frames into the rollout latent.

        Runs under ``no_grad`` during collection: the policy acts on the latent,
        but the learning signal for the encoder comes from the supervised
        world-model update, not from this forward pass. Gradients through a
        closed-loop simulator step would be meaningless anyway.
        """
        if self.perception is None:
            raise RuntimeError("perception conditioning requested without a module")
        if "depth" not in observation:
            raise KeyError(
                "environment perception() must return a 'depth' frame of shape "
                f"[N, {DEPTH_SHAPE[0]}, {DEPTH_SHAPE[1]}] with invalid pixels at "
                f"INVALID_DEPTH; got keys {sorted(observation)}"
            )
        return self.perception.encode(observation["depth"], observation.get("valid"))

    def _encode_clean_perception(self, state, scan, hit, depth):
        if getattr(self.perception, "world_frame", False):
            return self.perception.encode(
                scan, hit, depth, height_scan_orientation(state[1])
            )
        return self.perception.encode(scan, hit, depth)

    @torch.no_grad()
    def _burnin_hidden(self, history: dict[str, torch.Tensor]) -> torch.Tensor:
        """Recompute recurrent context with current weights, within one episode.

        The finite prefix is truncated BPTT context, not a cached hidden state
        from older model weights. Padded rows leave the zero reset state intact.
        """
        batch, length = history["mask"].shape
        hidden = self.perception.initial_hidden(batch, self.device)
        if length == 0:
            return hidden
        # Recorded frames are independent inputs to the encoders and WM. Batch
        # those computations; only the GRU recurrence must run in time order.
        historical_state = self._as_state(history["s"].flatten(0, 1))
        features = self._encode_clean_perception(
            historical_state,
            history["scan"].flatten(0, 1),
            history["hit"].flatten(0, 1),
            history["clean_depth"].flatten(0, 1).float(),
        )
        _, driver = self.wm.step(
            historical_state,
            history["a"].flatten(0, 1),
            history["a_prev"].flatten(0, 1),
            self.normalize_xi(history["xi"].flatten(0, 1)),
            features,
        )
        features = features.reshape(batch, length, -1)
        driver = driver.reshape(batch, length, -1)
        for step in range(length):
            next_hidden = self.perception.advance_hidden(
                features[:, step], driver[:, step], hidden
            )
            hidden = torch.where(history["mask"][:, step, None], next_hidden, hidden)
        return hidden

    def _clean_prediction(self, state, action, previous, xi, scan, hit, depth, hidden):
        features = self._encode_clean_perception(state, scan, hit, depth)
        state, driver = self.wm.step(state, action, previous, xi, features)
        hidden, scan, logits, depth = self.perception.step(
            features, driver, hidden, _valid_depth(depth)
        )
        return state, hidden, scan, logits, depth

    @staticmethod
    def _perception_errors(scan, logits, depth, target_scan, target_hit, target_depth):
        # Pixel/cell means prevent resolution from scaling the model objective.
        height_error = torch.where(target_hit, scan - target_scan.float(), 0.0)
        height_count = target_hit.sum(-1).clamp_min(1)
        depth_valid = _valid_depth(target_depth)
        depth_error = torch.where(depth_valid, depth - target_depth.float(), 0.0)
        depth_count = depth_valid.flatten(1).sum(-1).clamp_min(1)
        height_mse = height_error.square().sum(-1) / height_count
        depth_mse = depth_error.square().flatten(1).sum(-1) / depth_count
        hit_bce = nn.functional.binary_cross_entropy_with_logits(
            logits, target_hit.to(logits.dtype), reduction="none"
        ).mean(-1)
        return height_mse, depth_mse, hit_bce

    def _clean_world_model_rollout(self, sample, window):
        state = self._as_state(sample["s"][:, 0])
        hidden = self._burnin_hidden(sample["burnin"])
        scan, hit = sample["scan"][:, 0].float(), sample["hit"][:, 0]
        depth = sample["clean_depth"][:, 0].float()
        losses, physical, normalized, sensory = [], [], [], []
        reconstruction_losses = []
        height_weight = self.sensor_cfg.perception_height_weight
        depth_weight = self.sensor_cfg.perception_depth_weight
        cap_ratio = self.sensor_cfg.perception_decoder_physics_ratio
        std = torch.maximum(self._norm_std(self.wm.out_norm), self._floor)
        for step in range(window):
            state, hidden, scan, logits, depth = self._clean_prediction(
                state,
                sample["a"][:, step],
                sample["a_prev"][:, step],
                self.normalize_xi(sample["xi"][:, step]),
                scan,
                hit,
                depth,
                hidden,
            )
            hit = logits.sigmoid()
            mask = sample["mask"][:, step]
            error = self.wm.state_error(state, self._as_state(sample["s1"][:, step]))
            height_mse, depth_mse, hit_bce = self._perception_errors(
                scan,
                logits,
                depth,
                sample["scan1"][:, step],
                sample["hit1"][:, step],
                sample["clean_depth1"][:, step],
            )
            # Physical SSE is unchanged. Sensor losses have fixed metric scales:
            # height / 1 m, ERP / 8 m, and hit BCE; all averaged per image.
            physics = error.square().sum(-1)
            losses.append(
                (
                    (
                        physics
                        + height_weight * height_mse
                        + depth_weight * (depth_mse / CLEAN_DEPTH_CLIP_M**2)
                        + hit_bce
                    )
                    * mask
                ).sum()
            )
            if cap_ratio is not None:
                reconstruction_losses.append(
                    (
                        (
                            height_weight * height_mse
                            + depth_weight * (depth_mse / CLEAN_DEPTH_CLIP_M**2)
                            + hit_bce
                        )
                        * mask
                    ).sum()
                )
            physical.append((error.square().mean(-1) * mask).sum())
            normalized.append(((error / std).square().mean(-1) * mask).sum())
            sensory.append(
                torch.stack(
                    (
                        (height_mse * mask).sum(),
                        (depth_mse * mask).sum(),
                        (hit_bce * mask).sum(),
                    )
                )
            )
        means = torch.stack(sensory).sum(0) / sample["mask"].sum().clamp_min(1)
        return {
            "state": state,
            "latent": None,
            "losses": losses,
            "reconstruction_loss": torch.stack(reconstruction_losses).sum()
            if reconstruction_losses
            else None,
            "physical_errors": physical,
            "normalized_errors": normalized,
            "latent_errors": [],
            "scan_metrics": {
                "Perception/clean_height_rmse_m": means[0].sqrt().detach(),
                "Perception/clean_depth_rmse_m": means[1].sqrt().detach(),
                "Perception/height_hit_bce": means[2].detach(),
                "Loss/height_prediction": means[0].detach(),
                "Loss/depth_prediction": (means[1] / CLEAN_DEPTH_CLIP_M**2).detach(),
                "Loss/height_hit": means[2].detach(),
                **self._perception_loss_metrics,
            },
        }

    def _latent_at(
        self, sample: dict[str, torch.Tensor], index: int, *, next_state: bool = False
    ) -> torch.Tensor:
        frame = sample["depth1" if next_state else "depth"][:, index]
        return self.perception.encode(frame, _valid_depth(frame))

    def _reconstruction_loss(
        self,
        latent: torch.Tensor,
        sample: dict[str, torch.Tensor],
        index: int,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct the recorded height scan from a latent.

        The scan is the encoder's supervision target in metric space; the
        decoder is scored with the same alive mask as the dynamics so a window
        never trains on frames past a reset.
        """
        scan = sample["scan"][:, index].float()
        hit = sample["hit"][:, index]
        predicted_scan, hit_logit = self.perception.decode(latent)
        observed = hit & mask[:, None].bool()
        height_error = torch.where(observed, predicted_scan - scan, 0.0)
        reconstruction = height_error.square().sum(-1)
        bce = nn.functional.binary_cross_entropy_with_logits(
            hit_logit, hit.to(scan.dtype), reduction="none"
        ).mean(-1)
        return (
            ((reconstruction + bce) * self.sensor_cfg.perception_reconstruction_weight)
            .mul(mask)
            .sum()
        )

    def _scan_metrics(
        self,
        latent: torch.Tensor,
        sample: dict[str, torch.Tensor],
        index: int,
        mask: torch.Tensor,
        *,
        next_state: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Report the predicted latent's decoded scan error in metres.

        Two numbers, kept separate on purpose: the latent L2 says whether the
        rollout state stayed close, and the decoded MAE says whether the latent
        still carries the terrain. A shrinking latent looks healthy under the
        first and fails the second.
        """
        scan = sample["scan1" if next_state else "scan"][:, index].float()
        hit = sample["hit1" if next_state else "hit"][:, index]
        predicted_scan, hit_logit = self.perception.decode(latent)
        denominator = mask.sum().clamp_min(1.0)
        observed = hit & mask[:, None].bool()
        height_error = torch.where(observed, predicted_scan - scan, 0.0)
        # Losses are batch sums here; update_world_model divides once by B.
        sse = (height_error.square().sum(-1) * mask).sum()
        hit_count = (hit * mask[:, None]).sum().clamp_min(1.0)
        mae = (height_error.abs() * mask[:, None]).sum() / hit_count
        bce = (
            nn.functional.binary_cross_entropy_with_logits(
                hit_logit, hit.to(scan.dtype), reduction="none"
            ).mean(-1)
            * mask
        ).sum() / denominator
        return {
            "Perception/predicted_scan_mae_m": mae.detach(),
            "Perception/predicted_hit_bce": bce.detach(),
            "Perception/predicted_sse": sse,
        }
