"""Original network definitions; parameter registration order is preserved."""
from __future__ import annotations

from collections.abc import Sequence

import torch

from mimic_baseline.tasks.supermimic.contracts.layouts import TaskLayout
from torch import nn

from mimic_baseline.tasks.supermimic.core.mdp import (
    ACT_DIM,
    INV_DIM,
    NUM_J,
    XI_DIM,
    RELATIVE_ORIENTATION_DIM,
)
from mimic_baseline.tasks.supermimic.data.motion import CONTROL_DT
from mimic_baseline.tasks.supermimic.learning.modules.perception import (
    DEPTH_CLIP_M,
    HEIGHT_SCAN_DIM,
    LATENT_DIM,
    DepthEncoder,
    HeightEncoder,
)
from mimic_baseline.tasks.supermimic.core.recovery import recovery_yaw_mat
from mimic_baseline.tasks.supermimic.core.rotations import (
    mat_to_6d,
    rot6d_to_mat,
    yaw_mat,
)


from ..networks.normalization import RunningNorm
from ..networks.mlp import _mlp
# p(3) + rot6d increment(6) + v(3) + w(3) + q(29) + qd(29)
WM_OUT = 3 + 6 + 3 + 3 + NUM_J + NUM_J
# 6-D encoding of the identity rotation in ``mat_to_6d`` order, which flattens
# the first two matrix columns row-major: [R00, R01, R10, R11, R20, R21].
# The network regresses the residual around it so a zero output means "no change".
IDENTITY_6D = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])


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
        action_dim: int = ACT_DIM,
        layout: TaskLayout | None = None,
    ):
        super().__init__()
        if target_mode not in ("residual", "increment"):
            raise ValueError(
                f"target_mode must be 'residual' or 'increment', got {target_mode!r}"
            )
        if latent_dim < 0:
            raise ValueError(f"latent_dim must be non-negative, got {latent_dim}")
        self.target_mode = target_mode
        self._heading = recovery_yaw_mat if recovery_enabled else yaw_mat
        self.latent_dim = int(latent_dim)
        self.layout = layout or TaskLayout(29, tuple(range(action_dim)), 14)
        self.action_dim = self.layout.action_dim
        self.in_dim = self.layout.invariant_dim + 2 * self.action_dim + self.layout.xi_dim + self.latent_dim
        self.out_dim = self.layout.state_dim + self.latent_dim
        self.net = _mlp(
            self.in_dim,
            hidden,
            self.out_dim,
            activation=nn.SiLU,
            layer_norm=True,
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)

    def inputs(
        self,
        S: tuple[torch.Tensor, ...],
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi_n: torch.Tensor,
        latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from mimic_baseline.tasks.supermimic.core.mdp import invariant_features

        features = torch.cat(
            (invariant_features(S, heading=self._heading(S[1])), a, a_prev, xi_n),
            dim=-1,
        )
        if self.latent_dim:
            if latent is None or latent.shape[-1] != self.latent_dim:
                got = None if latent is None else tuple(latent.shape)
                raise ValueError(
                    f"latent must end in {self.latent_dim} for perception "
                    f"conditioning, got {got}"
                )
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
                raise ValueError(
                    "this world model was built without a perception latent"
                )
            return target
        if latent is None or latent1 is None:
            raise ValueError(
                "a perception world model requires both latent and latent1 targets"
            )
        return torch.cat((target, latent1 - latent), dim=-1)

    def physical_targets(
        self,
        S: tuple[torch.Tensor, ...],
        S1: tuple[torch.Tensor, ...],
    ) -> torch.Tensor:
        """Return only the 73-D physical part, without the latent residual.

        Diagnostics still need a physical-only error when the perception branch
        is active; routing that through :meth:`targets` would force a sentinel
        latent and mix a meaningless latent term into the report.
        """
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        heading = self._heading(R)
        body_from_world = R.transpose(-1, -2)
        dt = CONTROL_DT if self.target_mode == "residual" else 0.0
        return torch.cat(
            (
                (
                    heading.transpose(-1, -2) @ ((p1 - p) - dt * v1).unsqueeze(-1)
                ).squeeze(-1),
                mat_to_6d(body_from_world @ R1) - IDENTITY_6D.to(R1.device),
                (body_from_world @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                (body_from_world @ (w1 - w).unsqueeze(-1)).squeeze(-1),
                (q1 - q) - dt * qd1,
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
        ``(S1, z1)``, because ``z`` is a rollout state alongside the 73-D state
        and must be threaded through imagination exactly like it.
        """
        x = self.in_norm(self.inputs(S, a, a_prev, xi_n, latent))
        normalized_delta = self.net(x)
        delta = normalized_delta * self.out_norm.std() + self.out_norm.mean
        next_state = self._physical_step(S, delta[..., :self.layout.state_dim])
        if not self.latent_dim:
            return next_state
        if latent is None:
            raise ValueError("a perception world model requires the current latent")
        return next_state, latent + delta[..., self.layout.state_dim:]

    def _physical_step(
        self,
        S: tuple[torch.Tensor, ...],
        delta: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Apply the shared 73-D physical transition for all WM variants."""
        p, R, v, w, q, qd = S
        dp, dr6, dv, dw, dq, dqd = delta.split((3, 6, 3, 3, self.layout.num_joints, self.layout.num_joints), dim=-1)
        heading = self._heading(R)
        dt = CONTROL_DT if self.target_mode == "residual" else 0.0
        # Velocity first, then integrate position with the *updated* velocity:
        # this mirrors :meth:`targets`, so a zero residual reproduces
        # constant-velocity extrapolation.
        v1 = v + (R @ dv.unsqueeze(-1)).squeeze(-1)
        w1 = w + (R @ dw.unsqueeze(-1)).squeeze(-1)
        qd1 = qd + dqd
        return (
            p + dt * v1 + (heading @ dp.unsqueeze(-1)).squeeze(-1),
            R @ rot6d_to_mat(IDENTITY_6D.to(R.device) + dr6),
            v1,
            w1,
            q + dt * qd1 + dq,
            qd1,
        )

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
        body_from_world = R.transpose(-1, -2)
        error = torch.cat(
            (
                (heading.transpose(-1, -2) @ (p_hat - p).unsqueeze(-1)).squeeze(-1),
                mat_to_6d(body_from_world @ (R_hat - R)),
                (body_from_world @ (v_hat - v).unsqueeze(-1)).squeeze(-1),
                (body_from_world @ (w_hat - w).unsqueeze(-1)).squeeze(-1),
                q_hat - q,
                qd_hat - qd,
            ),
            dim=-1,
        )
        if self.latent_dim and latent_hat is not None and latent is not None:
            return torch.cat((error, latent_hat - latent), dim=-1)
        return error


class RecurrentWorldModel(WorldModel):
    """Predict 73 physical increments and a raw 64-D recurrent driver.

    Reuses the physical-only input, target, error and integration contracts of
    ``WorldModel``. Current height/depth features condition the transition; the
    driver is learned through recurrent reconstruction, never normalized by
    physical target statistics or accumulated as a latent residual.
    """

    def __init__(
        self,
        hidden: Sequence[int] = (2048, 2048, 2048),
        target_mode: str = "residual",
        *,
        recovery_enabled: bool = False,
    ):
        nn.Module.__init__(self)
        self.layout = TaskLayout()  # Historical perception-only constructor.
        if target_mode not in ("residual", "increment"):
            raise ValueError(
                f"target_mode must be 'residual' or 'increment', got {target_mode!r}"
            )
        self.target_mode = target_mode
        self._heading = recovery_yaw_mat if recovery_enabled else yaw_mat
        # Keep inherited targets/state_error strictly physical-only.
        self.latent_dim = 0
        self.feature_dim = 2 * LATENT_DIM
        self.driver_dim = LATENT_DIM
        self.in_dim = INV_DIM + ACT_DIM + ACT_DIM + XI_DIM + self.feature_dim
        self.out_dim = WM_OUT + self.driver_dim
        self.net = _mlp(
            self.in_dim,
            hidden,
            self.out_dim,
            activation=nn.SiLU,
            layer_norm=True,
        )
        # A nonzero driver head keeps input/trunk gradients alive on step one.
        nn.init.zeros_(self.net[-1].weight[:WM_OUT])
        nn.init.zeros_(self.net[-1].bias[:WM_OUT])
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(WM_OUT, eps=1e-4)

    def inputs(
        self,
        S: tuple[torch.Tensor, ...],
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi_n: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        if features.shape[-1] != self.feature_dim:
            raise ValueError(
                f"features must end in {self.feature_dim}, got {tuple(features.shape)}"
            )
        return torch.cat((super().inputs(S, a, a_prev, xi_n), features), dim=-1)

    def step(
        self,
        S: tuple[torch.Tensor, ...],
        a: torch.Tensor,
        a_prev: torch.Tensor,
        xi_n: torch.Tensor,
        features: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        output = self.net(self.in_norm(self.inputs(S, a, a_prev, xi_n, features)))
        physical = output[..., :WM_OUT] * self.out_norm.std() + self.out_norm.mean
        return self._physical_step(S, physical), output[..., WM_OUT:]
