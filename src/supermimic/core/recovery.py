"""Coupled large-pose RSI and tracking hazards; all runtime geometry is on GPU."""

from __future__ import annotations

import torch

from supermimic.core.configuration import (
    DEFAULT_MDP_CFG,
    DEFAULT_TIMING_CFG,
    RecoveryCfg,
    TimingCfg,
)

# Compatibility aliases for old checkpoint/provenance tooling.  Runtime code
# resolves values from an explicit RecoveryCfg/TimingCfg pair.
RECOVERY_PROBABILITY = DEFAULT_MDP_CFG.recovery.reset_probability
GROUND_CLEARANCE = DEFAULT_MDP_CFG.recovery.ground_clearance
PROTECTION_SECONDS = DEFAULT_MDP_CFG.recovery.protection_seconds
PROTECTION_STEPS = DEFAULT_MDP_CFG.recovery.protection_steps(DEFAULT_TIMING_CFG)
ENDPOINT_THRESHOLD = DEFAULT_MDP_CFG.recovery.endpoint_threshold
POSITION_WIDTH = DEFAULT_MDP_CFG.recovery.position_width
TILT_WIDTH = DEFAULT_MDP_CFG.recovery.tilt_width
ROOT_TIME_CONSTANT = DEFAULT_MDP_CFG.recovery.root_time_constant
ENDPOINT_TIME_CONSTANT = DEFAULT_MDP_CFG.recovery.endpoint_time_constant
TRACKING_GROUPS = DEFAULT_MDP_CFG.recovery.tracking_groups


def _cfg(value: RecoveryCfg | None) -> RecoveryCfg:
    return DEFAULT_MDP_CFG.recovery if value is None else value


def _timing(value: TimingCfg | None, dt: float | None = None) -> TimingCfg:
    if dt is not None:
        return TimingCfg(physics_dt=dt, decimation=1)
    return DEFAULT_TIMING_CFG if value is None else value


def remaining_protection(
    recovery_role: torch.Tensor,
    ep_step: torch.Tensor,
    *,
    recovery_cfg: RecoveryCfg | None = None,
    timing: TimingCfg | None = None,
) -> torch.Tensor:
    """Normalized remaining time at the source state, never a new replay clock."""
    cfg = _cfg(recovery_cfg)
    steps = cfg.protection_steps(_timing(timing))
    return recovery_role * ((steps - ep_step).clamp(0, steps).float() / steps)


def _probabilities(dt: float, recovery_cfg: RecoveryCfg | None = None) -> tuple[float, float]:
    # Kernel scalar arguments avoid constructing/copying tiny host tensors.
    cfg = _cfg(recovery_cfg)
    return (
        min(max(dt / cfg.root_time_constant, 0.0), 1.0),
        min(max(dt / cfg.endpoint_time_constant, 0.0), 1.0),
    )


def recovery_provenance(
    enabled: bool,
    term_height=0.20,
    term_tilt=0.8,
    *,
    layout,
    recovery_cfg: RecoveryCfg | None = None,
    timing: TimingCfg | None = None,
) -> dict:
    """Describe the actual fixed scheme in checkpoints and the run config."""

    cfg = _cfg(recovery_cfg)
    clock = _timing(timing)
    dt = clock.control_dt
    root_probability, endpoint_probability = _probabilities(dt, cfg)
    parameters = (
        (term_height, cfg.root_time_constant, root_probability, cfg.position_width),
        (term_tilt, cfg.root_time_constant, root_probability, cfg.tilt_width),
        (cfg.endpoint_threshold, cfg.endpoint_time_constant, endpoint_probability, cfg.position_width),
        (cfg.endpoint_threshold, cfg.endpoint_time_constant, endpoint_probability, cfg.position_width),
    )
    return {
        "enabled": bool(enabled),
        "reset_probability": cfg.reset_probability,
        "protection_seconds": cfg.protection_seconds,
        "protection_steps": cfg.protection_steps(clock),
        "ground_clearance_m": cfg.ground_clearance,
        "control_dt": dt,
        "tracking_groups": {
            name: {
                "threshold": threshold,
                "time_constant_s": seconds,
                "probability_per_step": probability,
                "smoothing_width": width,
            }
            for name, (threshold, seconds, probability, width) in zip(cfg.tracking_groups, parameters, strict=True)
        },
        "real_hazard": "independent_group_bernoulli_or",
        "imagined_hazard": "gate * (1 - product(1 - probability * sigmoid_score))",
        "protection_clock": "pre_step_episode_age",
        "tracking_state": "post_step_state_and_next_reference",
        "critic_context": "role * clamp(200 - episode_age, 0, 200) / 200",
        "critic_extra_scalars": int(enabled),
        "actor_observation_dim": layout.obs_dim,
        "action_dim": layout.action_dim,
        "actor_unchanged": True,
        "time_limit_semantics": "real_collection_truncation_only",
    }


def sample_tracking_terminations(
    raw,
    recovery_role,
    ep_step,
    *,
    dt: float | None = None,
    cfg: RecoveryCfg | None = None,
    recovery_cfg: RecoveryCfg | None = None,
    timing: TimingCfg | None = None,
):
    """Four independent group draws, gated by the pre-transition age."""
    cfg = _cfg(recovery_cfg or cfg)
    clock = _timing(timing)
    draws = torch.rand(raw.shape, device=raw.device)
    probability_dt = clock.control_dt if dt is None else dt
    root_probability, endpoint_probability = _probabilities(probability_dt, cfg)
    accepted = torch.cat((draws[..., :2] < root_probability, draws[..., 2:] < endpoint_probability), -1)
    gate = ~(recovery_role & (ep_step < cfg.protection_steps(clock)))
    return raw & accepted & gate[..., None]


def soft_tracking_hazard(
    errors,
    recovery_role,
    ep_step,
    *,
    term_height=0.20,
    term_tilt=0.8,
    dt: float | None = None,
    cfg: RecoveryCfg | None = None,
    recovery_cfg: RecoveryCfg | None = None,
    timing: TimingCfg | None = None,
):
    """Expected group-OR hazard, with one probability factor per group."""
    cfg = _cfg(recovery_cfg or cfg)
    clock = _timing(timing)
    probability_dt = clock.control_dt if dt is None else dt
    root_probability, endpoint_probability = _probabilities(probability_dt, cfg)
    height_alive = 1 - root_probability * torch.sigmoid((errors[..., 0] - term_height) / cfg.position_width)
    tilt_alive = 1 - root_probability * torch.sigmoid((errors[..., 1] - term_tilt) / cfg.tilt_width)
    endpoints_alive = 1 - endpoint_probability * torch.sigmoid(
        (errors[..., 2:] - cfg.endpoint_threshold) / cfg.position_width
    )
    hazard = 1 - height_alive * tilt_alive * endpoints_alive.prod(-1)
    gate = ~(recovery_role & (ep_step < cfg.protection_steps(clock)))
    # Multiplication deliberately preserves NaN even on protected rows.
    return gate * hazard


def recovery_yaw_mat(matrix: torch.Tensor) -> torch.Tensor:
    """Usual yaw, with a finite transverse-axis choice at a vertical X axis.

    Heading is undefined there. Select the projected Y axis before atan2 so
    even a masked row never differentiates atan2(0, 0). Nonfinite inputs remain
    nonfinite; this only resolves a finite rotation's coordinate singularity.
    """
    x, y = matrix[..., 0, 0], matrix[..., 1, 0]
    vertical = x.square() + y.square() < 1e-12
    x = torch.where(vertical, matrix[..., 1, 1], x)
    y = torch.where(vertical, -matrix[..., 0, 1], y)
    angle = torch.atan2(y, x)
    c, s = angle.cos(), angle.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(matrix.shape)


def tracking_errors(state, reference, body_state, *, body_indices=None):
    """Base height/tilt plus max ankle/wrist distance in RGMT waist alignment."""
    if body_indices is None:
        raise ValueError("tracking_errors requires explicit (anchor, feet, hands) body indices")
    waist, ankles, wrists = body_indices
    p, rotation = state[:2]
    body_p, body_r = body_state[:2]
    ref = reference.now.detach()
    reference_p, reference_r = ref.body_p, ref.body_R
    ref_anchor = reference_p[..., waist, :]
    anchor = torch.cat((body_p[..., waist, :2], ref_anchor[..., 2:3]), -1)
    heading = recovery_yaw_mat(body_r[..., waist, :, :] @ reference_r[..., waist, :, :].transpose(-1, -2))
    aligned = anchor.unsqueeze(-2) + (
        heading.unsqueeze(-3) @ (reference_p - ref_anchor.unsqueeze(-2)).unsqueeze(-1)
    ).squeeze(-1)
    distances = torch.linalg.vector_norm(aligned - body_p, dim=-1)
    return torch.stack(
        (
            (ref.p[..., 2] - p[..., 2]).abs(),
            (ref.R[..., 2, 2] - rotation[..., 2, 2]).abs(),
            torch.maximum(distances[..., ankles[0]], distances[..., ankles[1]]),
            torch.maximum(distances[..., wrists[0]], distances[..., wrists[1]]),
        ),
        -1,
    )


class RecoveryPlacement:
    """Load headed collision boxes once; place the actual perturbed FK pose."""

    def __init__(self, kin, usd_path, *, physics_variant=None, recovery_cfg=None):
        from supermimic.envs.collision_bounds import read_collision_bounds

        bounds = (
            read_collision_bounds(usd_path)
            if physics_variant is None
            else read_collision_bounds(usd_path, physics_variant=physics_variant)
        )
        required = getattr(kin, "recovery_required_bodies", ("neck_pitch_link",))
        missing = set(required) - bounds.keys()
        if not bounds or missing:
            raise ValueError(f"Recovery collision bounds missing required bodies: {sorted(missing)}")
        self.kin = kin
        self.recovery_cfg = _cfg(recovery_cfg)
        self.body_names = tuple(bounds)
        self.body_ids = torch.tensor([kin.body_names.index(name) for name in self.body_names], device=kin.device)
        boxes = torch.tensor(list(bounds.values()), device=kin.device, dtype=torch.float32)
        bits = torch.cartesian_prod(*[torch.arange(2, device=kin.device)] * 3)
        self.local_corners = torch.stack([boxes[:, bits[:, axis], axis] for axis in range(3)], -1)

    def corners(self, p, rotation, q):
        positions, rotations = self.kin.forward_poses(p, rotation, q)
        return positions[..., self.body_ids, None, :] + (
            rotations[..., self.body_ids, None, :, :] @ self.local_corners[..., None]
        ).squeeze(-1)

    def place(self, p, rotation, q, *, obstacles=None, floor_z=None):
        from supermimic.envs.collision_bounds import terrain_clearance_lift

        corners = self.corners(p, rotation, q)
        floor = p.new_zeros(p.shape[:-1]) if floor_z is None else floor_z
        # The caller applies this candidate only to recovery rows. Its lowest
        # collision corner starts 15 cm above the floor, then clears solids.
        clearance = self.recovery_cfg.ground_clearance
        lift = floor + clearance - corners[..., 2].amin(dim=(-1, -2))
        shift = torch.stack((torch.zeros_like(lift), torch.zeros_like(lift), lift), -1)
        placed = p + shift
        if obstacles is not None:
            placed = placed.clone()
            placed[..., 2] += terrain_clearance_lift(
                corners + shift[:, None, None],
                obstacles,
                floor,
                clearance,
            )
        return placed
