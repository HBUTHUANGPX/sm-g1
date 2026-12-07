"""Original network definitions; parameter registration order is preserved."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

from supermimic.contracts.layouts import TaskLayout
from supermimic.learning.config.networks import WorldModelCfg
from supermimic.learning.networks.mlp import MLP, activation_type
from supermimic.learning.networks.normalization import RunningNorm
from supermimic.math.rotations import (
    IDENTITY_6D,
    mat_to_6d,
    matmul3,
    matmul3_t,
    rot6d_to_mat,
    rotate_vec,
    rotate_vec_inv,
    so3_exp,
    so3_log,
    yaw_mat,
)
from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG
from supermimic.tasks.tracking.mdp import invariant_features
from supermimic.tasks.tracking.recovery import recovery_yaw_mat


class WorldModel(nn.Module):
    """Predict frame-local state increments from state, action pair, and xi.

    Position and linear/angular velocity are expressed in heading/body frames so
    the network never learns absolute world translation. Rotation is predicted as
    a 6-D increment around the identity and projected back onto SO(3), which is
    continuous everywhere (unlike a rotation vector at pi).

    ``a_{t-1}`` is part of the input because the actuator applies each command
    after 0-4 physics substeps (0-20 ms), i.e. at most one control step of delay.
    The transition therefore depends on the two most recent actions.
    """

    def __init__(
        self,
        hidden: Sequence[int] = (2048, 2048, 2048),
        target_mode: str = "residual",
        latent_dim: int = 0,
        *,
        recovery_enabled: bool = False,
        cfg: WorldModelCfg | None = None,
        layout: TaskLayout,
    ):
        super().__init__()
        if cfg is None:
            cfg = WorldModelCfg(hidden_dims=tuple(hidden), target_mode=target_mode)
        target_mode = cfg.target_mode
        if target_mode not in ("residual", "increment", "semi_implicit"):
            raise ValueError(f"target_mode must be 'residual', 'increment', or 'semi_implicit', got {target_mode!r}")
        rotation_mode = getattr(cfg, "rotation_mode", "6d")
        if rotation_mode not in ("6d", "so3"):
            raise ValueError(f"rotation_mode must be '6d' or 'so3', got {rotation_mode!r}")
        if latent_dim < 0:
            raise ValueError(f"latent_dim must be non-negative, got {latent_dim}")
        self.target_mode = target_mode
        self.rotation_mode = rotation_mode
        self._rot_dim = 3 if rotation_mode == "so3" else 6
        self._heading = recovery_yaw_mat if recovery_enabled else yaw_mat
        self.latent_dim = int(latent_dim)
        self.layout = layout
        self.action_dim = self.layout.action_dim
        self.in_dim = self.layout.invariant_dim + 2 * self.action_dim + self.layout.xi_dim + self.latent_dim
        self.physical_out_dim = self.layout.state_dim - (6 - self._rot_dim)
        self.out_dim = self.physical_out_dim + self.latent_dim
        self.net = MLP(
            self.in_dim,
            cfg.hidden_dims,
            self.out_dim,
            activation=activation_type(cfg.activation),
            layer_norm=cfg.layer_norm,
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=cfg.out_norm_eps)
        self.register_buffer("_identity_6d", IDENTITY_6D.clone(), persistent=False)

    def _identity_6d_for(self, reference: torch.Tensor) -> torch.Tensor:
        buf = getattr(self, "_identity_6d", None)
        if buf is None:
            buf = IDENTITY_6D.to(device=reference.device, dtype=reference.dtype)
            self.register_buffer("_identity_6d", buf, persistent=False)
            return buf
        if buf.device == reference.device and buf.dtype == reference.dtype:
            return buf
        return buf.to(device=reference.device, dtype=reference.dtype)

    def inputs(
        self,
        S: tuple[torch.Tensor, ...],
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi_n: torch.Tensor,
        latent: torch.Tensor | None = None,
        *,
        heading: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if heading is None:
            heading = self._heading(S[1])
        features = torch.cat(
            (invariant_features(S, heading=heading), a, a_prev, xi_n),
            dim=-1,
        )
        if self.latent_dim:
            if latent is None or latent.shape[-1] != self.latent_dim:
                got = None if latent is None else tuple(latent.shape)
                raise ValueError(f"latent must end in {self.latent_dim} for perception conditioning, got {got}")
            features = torch.cat((features, latent), dim=-1)
        elif latent is not None:
            raise ValueError("this world model was built without a perception latent")
        return features

    def targets(
        self,
        S: tuple[torch.Tensor, ...],
        S1: tuple[torch.Tensor, ...],
        latent: torch.Tensor | None = None,
        latent1: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the frame-local regression target from S to S1.

        ``target_mode="residual"`` (the default) puts position and joints on top
        of explicit integration, ``p' = p + dt*v' + R_h*dp`` and
        ``q' = q + dt*qd' + dq``, so a zero network output reproduces
        constant-velocity extrapolation instead of a zero increment. That is the
        Reproduced parameterization and gives the fit a physical prior.

        ``target_mode="increment"`` is the plain-delta control arm: it predicts
        the whole per-step displacement and has no such prior. It exists only so
        the two parameterizations can be compared under identical data.

        Rotation keeps the 6-D residual around identity in both modes, projected
        back onto SO(3) in :meth:`step`.

        With a perception latent the target grows by the latent's own residual
        ``z1 - z``. An identity prior is right here for the same reason it is
        right for the physical state: two consecutive camera frames at 50 Hz are
        far more alike than a fresh frame is to zero.
        """
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        target = self.physical_targets(S, S1)
        if not self.latent_dim:
            if latent is not None or latent1 is not None:
                raise ValueError("this world model was built without a perception latent")
            return target
        if latent is None or latent1 is None:
            raise ValueError("a perception world model requires both latent and latent1 targets")
        return torch.cat((target, latent1 - latent), dim=-1)

    def physical_targets(
        self,
        S: tuple[torch.Tensor, ...],
        S1: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Return only the physical part, without the latent residual.

        Diagnostics still need a physical-only error when the perception branch
        is active; routing that through :meth:`targets` would force a sentinel
        latent and mix a meaningless latent term into the report.
        """
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        heading = self._heading(R)
        dt = DEFAULT_MDP_CFG.timing.control_dt
        if self.target_mode == "semi_implicit":
            # BlinkMimic 4-substep semi-implicit trapezoidal drift (DRIFT_W = 0.625).
            a, b = dt * 0.375, dt * 0.625
            dp_raw = (p1 - p) - (a * v + b * v1)
            dq_raw = (q1 - q) - (a * qd + b * qd1)
        elif self.target_mode == "residual":
            dp_raw = (p1 - p) - dt * v1
            dq_raw = (q1 - q) - dt * qd1
        else:
            dp_raw = p1 - p
            dq_raw = q1 - q
        if getattr(self, "rotation_mode", "6d") == "so3":
            drot = so3_log(matmul3_t(R, R1))
            if self.target_mode == "semi_implicit":
                drot = drot - rotate_vec_inv(R, (dt * 0.375) * w + (dt * 0.625) * w1)
        else:
            drot = mat_to_6d(matmul3_t(R, R1)) - self._identity_6d_for(R1)
        return torch.cat(
            (
                rotate_vec_inv(heading, dp_raw),
                drot,
                rotate_vec_inv(R, v1 - v),
                rotate_vec_inv(R, w1 - w),
                dq_raw,
                qd1 - qd,
            ),
            dim=-1,
        )

    def step(
        self,
        S: tuple[torch.Tensor, ...],
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi_n: torch.Tensor,
        latent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...] | tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        """Advance one control step.

        Returns the next physical state. With a perception latent the result is
        ``(S1, z1)``, because ``z`` is a rollout state alongside the physical state
        and must be threaded through imagination exactly like it.
        """
        heading = self._heading(S[1])
        x = self.in_norm(self.inputs(S, a, a_prev, xi_n, latent, heading=heading))
        normalized_delta = self.net(x)
        delta = normalized_delta * self.out_norm.std() + self.out_norm.mean
        next_state = self._physical_step(S, delta[..., : self.physical_out_dim], heading=heading)
        if not self.latent_dim:
            return next_state
        if latent is None:
            raise ValueError("a perception world model requires the current latent")
        return next_state, latent + delta[..., self.physical_out_dim :]

    def _physical_step(
        self,
        S: tuple[torch.Tensor, ...],
        delta: torch.Tensor,
        *,
        heading: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Apply the shared physical transition for all WM variants."""
        p, R, v, w, q, qd = S
        rot_dim = getattr(self, "_rot_dim", 6)
        dp, drot, dv, dw, dq, dqd = delta.split(
            (3, rot_dim, 3, 3, self.layout.num_joints, self.layout.num_joints), dim=-1
        )
        if heading is None:
            heading = self._heading(R)
        dt = DEFAULT_MDP_CFG.timing.control_dt
        # Velocity first, then integrate position with the *updated* velocity:
        # this mirrors :meth:`targets`, so a zero residual reproduces
        # constant-velocity extrapolation.
        v1 = v + rotate_vec(R, dv)
        w1 = w + rotate_vec(R, dw)
        qd1 = qd + dqd
        if self.target_mode == "semi_implicit":
            a, b = dt * 0.375, dt * 0.625
            p1 = p + (a * v + b * v1) + rotate_vec(heading, dp)
            q1 = q + (a * qd + b * qd1) + dq
        elif self.target_mode == "residual":
            p1 = p + dt * v1 + rotate_vec(heading, dp)
            q1 = q + dt * qd1 + dq
        else:
            p1 = p + rotate_vec(heading, dp)
            q1 = q + dq
        if getattr(self, "rotation_mode", "6d") == "so3":
            if self.target_mode == "semi_implicit":
                drot = drot + rotate_vec_inv(R, (dt * 0.375) * w + (dt * 0.625) * w1)
            R1 = matmul3(R, so3_exp(drot))
        else:
            R1 = matmul3(R, rot6d_to_mat(self._identity_6d_for(R) + drot))
        return (p1, R1, v1, w1, q1, qd1)

    def state_error(
        self,
        S_hat: tuple[torch.Tensor, ...],
        S: tuple[torch.Tensor, ...],
        latent_hat: torch.Tensor | None = None,
        latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return same-time prediction errors in the reference state's frames.

        The layout matches the targets, but neither target mode integrates here:
        subtracting dt*v_hat or dt*qd_hat would penalize an exact moving-state
        prediction. Those priors belong only to physical_targets and step.

        Without a latent pair only the physical part is returned, even on a
        perception model. Diagnostics report physical error separately, and a
        sentinel latent there would inject a meaningless term into the metric.
        """
        p, R, v, w, q, qd = S
        p_hat, R_hat, v_hat, w_hat, q_hat, qd_hat = S_hat
        heading = self._heading(R)
        rot_err = (
            so3_log(matmul3_t(R, R_hat))
            if getattr(self, "rotation_mode", "6d") == "so3"
            else mat_to_6d(matmul3_t(R, R_hat - R))
        )
        error = torch.cat(
            (
                rotate_vec_inv(heading, p_hat - p),
                rot_err,
                rotate_vec_inv(R, v_hat - v),
                rotate_vec_inv(R, w_hat - w),
                q_hat - q,
                qd_hat - qd,
            ),
            dim=-1,
        )
        if self.latent_dim and latent_hat is not None and latent is not None:
            return torch.cat((error, latent_hat - latent), dim=-1)
        return error
