"""Unit tests for BlinkMimic-aligned algorithms, MuonAdam, and masked/graphed primitives."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from supermimic.contracts.layouts import TaskLayout
from supermimic.data.sampling import MasterySampler
from supermimic.envs.actuators.joint_delay import JointDelayBuffer
from supermimic.learning.algorithms.rollout import MuonAdam, StateMirror
from supermimic.learning.config.networks import WorldModelCfg
from supermimic.learning.modules.world_model import WorldModel
from supermimic.learning.networks.mlp import MLP
from supermimic.learning.storage.replay_buffer import ReplayBuffer
from supermimic.math.rotations import so3_exp


def _random_state(batch: int, num_joints: int):
    p = torch.randn(batch, 3)
    R = so3_exp(torch.randn(batch, 3) * 0.5)
    v = torch.randn(batch, 3)
    w = torch.randn(batch, 3)
    q = torch.randn(batch, num_joints)
    qd = torch.randn(batch, num_joints)
    return (p, R, v, w, q, qd)


def test_world_model_so3_semi_implicit_round_trip():
    torch.manual_seed(0)
    layout = TaskLayout(6, tuple(range(6)), 2)
    for target_mode in ("residual", "increment", "semi_implicit"):
        for rotation_mode in ("6d", "so3"):
            cfg = WorldModelCfg(hidden_dims=(16, 16), target_mode=target_mode, rotation_mode=rotation_mode)
            wm = WorldModel(cfg=cfg, layout=layout)
            s0 = _random_state(8, 6)
            s1 = _random_state(8, 6)
            tgt = wm.physical_targets(s0, s1)
            rebuilt = wm._physical_step(s0, tgt)
            for a, b in zip(rebuilt, s1):
                torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_state_mirror_is_involution():
    torch.manual_seed(1)
    names = ("left_hip_pitch", "right_hip_pitch", "left_hip_roll", "right_hip_roll", "waist_yaw", "waist_pitch")
    layout = TaskLayout(len(names), tuple(range(len(names))), 2)
    mirror = StateMirror(names, layout, torch.device("cpu"))
    s = _random_state(5, len(names))
    s2 = mirror.state(mirror.state(s))
    for a, b in zip(s, s2):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    act = torch.randn(5, len(names))
    torch.testing.assert_close(mirror.actions(mirror.actions(act)), act)
    xi = torch.randn(5, layout.xi_dim)
    torch.testing.assert_close(mirror.xi(mirror.xi(xi)), xi)


def test_muon_adam_multi_layer_and_single_layer_fallback():
    torch.manual_seed(2)
    # Multi-layer: has both Muon (hidden) and Adam (first/last + biases)
    m_multi = MLP(8, (16, 16), 4)
    opt_multi = MuonAdam(m_multi, [m_multi], lr=1e-3)
    assert opt_multi.muon is not None
    x = torch.randn(4, 8)
    m_multi(x).sum().backward()
    opt_multi.step()
    assert opt_multi.state
    sd = opt_multi.state_dict()
    opt_multi.load_state_dict(sd)

    # Single-layer: no hidden Linear -> muon is None, falls back cleanly to Adam
    m_single = MLP(8, (16,), 4)
    opt_single = MuonAdam(m_single, [m_single], lr=1e-3)
    assert opt_single.muon is None
    m_single(x).sum().backward()
    opt_single.step()
    assert opt_single.state
    sd_s = opt_single.state_dict()
    assert sd_s["muon"] is None
    opt_single.load_state_dict(sd_s)


def test_delay_buffer_masked_reset_matches_indexed_reset():
    torch.manual_seed(3)
    b_idx = JointDelayBuffer(max_delay=4, num_envs=6, num_joints=3, device="cpu")
    b_msk = JointDelayBuffer(max_delay=4, num_envs=6, num_joints=3, device="cpu")
    lags0 = torch.randint(0, 5, (6, 3), dtype=torch.int)
    b_idx.set_time_lag(lags0)
    b_msk.set_time_lag(lags0)
    for _ in range(3):
        v = torch.randn(6, 3)
        torch.testing.assert_close(b_idx.compute(v), b_msk.compute(v))

    reset_mask = torch.tensor([True, False, True, False, False, True])
    reset_ids = reset_mask.nonzero(as_tuple=False).squeeze(-1)
    new_lags = torch.randint(0, 5, (6, 3), dtype=torch.int)
    b_idx.set_time_lag(new_lags[reset_ids], reset_ids)
    b_idx.reset(reset_ids)
    b_msk.set_time_lag_masked(new_lags, reset_mask)
    b_msk.reset_masked(reset_mask)

    for _ in range(4):
        v = torch.randn(6, 3)
        torch.testing.assert_close(b_idx.compute(v), b_msk.compute(v))


def test_mastery_sampler_masked_and_graph_safe_parity():
    torch.manual_seed(4)
    num_frames, bin_frames = 100, 25
    num_bins = num_frames // bin_frames
    motion = SimpleNamespace(
        num_frames=num_frames,
        num_bins=num_bins,
        bin_frames=bin_frames,
        frame_bin=torch.arange(num_frames) // bin_frames,
        bin_start=torch.arange(num_bins) * bin_frames,
        clip_id=torch.zeros(num_frames, dtype=torch.long),
        clip_end=torch.tensor([num_frames], dtype=torch.long),
        sharded=False,
    )
    s1 = MasterySampler(motion, num_envs=8, device="cpu", update_interval=16)
    s2 = MasterySampler(motion, num_envs=8, device="cpu", update_interval=16)

    init_frames = torch.tensor([0, 25, 50, 75, 10, 35, 60, 80])
    all_ids = torch.arange(8)
    s1.reset(all_ids, init_frames)
    s2.reset_masked(torch.ones(8, dtype=torch.bool), init_frames)

    q = torch.rand(8)
    term = torch.tensor([False, True, False, False, True, False, False, False])
    trunc = torch.zeros(8, dtype=torch.bool)
    s1.record_step(init_frames, q, term, trunc)
    s2.record_step_no_update(init_frames, q, term, trunc)
    s2.advance_clock_and_maybe_update()

    assert torch.equal(s1.pending_counts, s2.pending_counts)
    assert torch.equal(s1.pending_failures, s2.pending_failures)
    assert torch.equal(s1._active, s2._active)

    # sample_frames_graph_safe stays strictly within [0, num_frames)
    f_gs, b_gs = s2.sample_frames_graph_safe(256)
    assert f_gs.shape == (256,) and b_gs.shape == (256,)
    assert (f_gs >= 0).all() and (f_gs < num_frames).all()
    assert (b_gs >= 0).all() and (b_gs < num_bins).all()


def test_replay_buffer_add_graphed_matches_add():
    torch.manual_seed(5)
    layout = TaskLayout(5, tuple(range(5)), 2)
    rb1 = ReplayBuffer(10, 4, "cpu", layout=layout)
    rb2 = ReplayBuffer(10, 4, "cpu", layout=layout)
    ptr_t = torch.zeros(1, dtype=torch.long)
    for step in range(12):
        out = {
            "s": torch.randn(4, layout.state_dim),
            "s1": torch.randn(4, layout.state_dim),
            "a": torch.randn(4, layout.action_dim),
            "a_prev": torch.randn(4, layout.action_dim),
            "f": torch.randint(0, 50, (4,), dtype=torch.long),
            "xi": torch.randn(4, layout.xi_dim),
            "done": torch.zeros(4, dtype=torch.bool),
            "ep_step": torch.full((4,), step, dtype=torch.long),
            "ref_id": torch.zeros(4, dtype=torch.long),
            "ref_phase": torch.full((4,), step, dtype=torch.long),
            "scene_id": torch.zeros(4, dtype=torch.long),
        }
        rb1.add(out)
        ptr_t.fill_(rb2.ptr)
        rb2.add_graphed(out, ptr_t)
        rb2.advance_graphed()

    assert rb1.ptr == rb2.ptr and rb1.size == rb2.size
    for name in rb1._fields:
        assert torch.equal(rb1.data[name], rb2.data[name]), f"mismatch in field {name}"


def test_clip_rows_to_median_clips_outlier_rows_only():
    from supermimic.learning.algorithms.rollout import clip_rows_to_median

    x = torch.zeros(5, 3, requires_grad=True)
    y = clip_rows_to_median(x, kappa=3.0)
    # Row norms: [1, 1, 1, 1, 100] -> median = 1.0 -> threshold = 3.0
    grad_out = torch.tensor(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [100.0, 0.0, 0.0]]
    )
    y.backward(grad_out)
    row_norms = x.grad.norm(dim=-1)
    torch.testing.assert_close(row_norms[:4], torch.ones(4))
    torch.testing.assert_close(row_norms[4], torch.tensor(3.0))


def test_policy_ref_skip_forward_and_state_dict():
    import torch
    from supermimic.contracts.layouts import TaskLayout
    from supermimic.learning.config.networks import ActorCfg
    from supermimic.learning.modules.policy import Policy

    layout = TaskLayout(num_joints=29, action_indices=tuple(range(29)), num_bodies=14)
    q0 = torch.linspace(-0.5, 0.5, 29)
    alpha = torch.full((29,), 0.25)
    pi = Policy(
        layout.obs_dim,
        layout.goal_dim * 10,
        hist=10,
        layout=layout,
        cfg=ActorCfg(ref_skip=True),
        ref_q0=q0,
        ref_alpha=alpha,
        ref_goal_offset=15,
    )
    with torch.no_grad():
        pi.decoder[-1].weight.zero_()
        pi.decoder[-1].bias.zero_()
    obs = torch.zeros(4, 10, layout.obs_dim)
    goal = torch.zeros(4, layout.goal_dim * 10)
    q_ref = torch.linspace(-0.2, 0.4, 29).expand(4, -1)
    goal[:, 15 : 15 + 29] = q_ref
    rel_ori = torch.zeros(4, 6)
    out = pi(obs, goal, relative_orientation=rel_ori)
    assert torch.allclose(out, (q_ref - q0) / alpha, atol=1e-6)

    # Reload into a fresh Policy without passing ref_q0/ref_alpha (as in evaluation pre-check)
    pi2 = Policy(
        layout.obs_dim,
        layout.goal_dim * 10,
        hist=10,
        layout=layout,
        cfg=ActorCfg(ref_skip=True),
        ref_goal_offset=15,
    )
    pi2.load_state_dict(pi.state_dict(), strict=True)
    out2 = pi2(obs, goal, relative_orientation=rel_ori)
    assert torch.allclose(out2, out, atol=1e-6)
