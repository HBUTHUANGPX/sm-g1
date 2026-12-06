from types import SimpleNamespace

import pytest
import torch

from supermimic.contracts.layouts import TaskLayout
from supermimic.learning import Policy, WorldModel
from supermimic.learning.storage import ReplayBuffer
from supermimic.tasks.tracking.mdp import MDP, flatten_state, normalize_xi, unflatten_state


def test_small_robot_learning_forward_backward_and_replay():
    layout = TaskLayout(5, (3, 0), 2)
    p = torch.zeros(2, 3)
    q = torch.randn(2, 5, requires_grad=True)
    state = (p, torch.eye(3).expand(2, 3, 3), p, p, q, q * 0.1)
    packed = flatten_state(state)
    restored = unflatten_state(packed, layout=layout)
    assert torch.equal(restored[4], q)
    xi = torch.zeros(2, layout.xi_dim)
    normalized = normalize_xi(xi, layout=layout)
    kin = SimpleNamespace(
        joint_names=tuple("abcde"),
        action_indices=(3, 0),
        action_dim=2,
        tracked_body_names=("root", "tip"),
        q_lo=-torch.ones(5),
        q_hi=torch.ones(5),
    )
    mdp = MDP(kin, SimpleNamespace(kin=kin), torch.zeros(5))
    obs = mdp.obs(state, torch.zeros(2, 2), xi)
    assert obs.shape == (2, 18)
    wm = WorldModel(hidden=(16,), layout=layout)
    assert wm.in_dim == 23 + 4 + 9 and wm.out_dim == 25
    action = torch.randn(2, 2, requires_grad=True)
    next_state = wm.step(state, action, action, normalized)
    loss = wm.state_error(next_state, state).square().sum()
    loss.backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(action.grad).all()
    policy = Policy(layout.obs_dim, layout.goal_dim, hist=1, hidden=(16,), layout=layout)
    assert policy.decoder[-1].out_features == 2
    replay = ReplayBuffer(4, 2, "cpu", layout=layout)
    assert replay.data["s"].shape == (4, 2, 25)
    assert replay.data["xi"].shape == (4, 2, 9)


def test_explicit_g1_layout_is_numerically_identical():
    layout = TaskLayout(29, tuple(range(29)), 14)
    torch.manual_seed(71)
    from importlib import import_module

    from test_learning_contracts import PREFIX, frozen_imports

    with frozen_imports():
        old = import_module(PREFIX + "learning.models").WorldModel(hidden=(16,), action_dim=29)
    torch.manual_seed(71)
    new = WorldModel(hidden=(16,), layout=layout)
    for key, value in old.state_dict().items():
        assert torch.equal(value, new.state_dict()[key]), key
    assert layout.wm_error_floor[-29:] == (0.05,) * 29


def test_small_robot_critic_and_history_noise():

    from supermimic.data.reference import ReferenceBatch, ReferenceExpiry, ReferenceState
    from supermimic.learning.algorithms import SuperMimicAlgorithm

    layout = TaskLayout(5, (3, 0), 2)
    p = torch.zeros(2, 3)
    R = torch.eye(3).expand(2, 3, 3)
    q = torch.zeros(2, 5)
    kin = SimpleNamespace(
        joint_names=tuple("abcde"),
        action_indices=(3, 0),
        action_dim=2,
        tracked_body_names=("root", "tip"),
        q_lo=-torch.ones(5),
        q_hi=torch.ones(5),
    )
    bodies = (
        p[:, None].expand(-1, 2, -1),
        R[:, None].expand(-1, 2, -1, -1),
        p[:, None].expand(-1, 2, -1),
        p[:, None].expand(-1, 2, -1),
    )
    kin.forward = lambda *args: bodies
    mdp = MDP(kin, SimpleNamespace(kin=kin), q[0])
    ref = ReferenceState(p, R, p, p, q, q, p, p, *bodies)
    batch = ReferenceBatch(ref, None, torch.ones(2, dtype=torch.bool), ReferenceExpiry(None, None, None), action_dim=2)
    features = mdp.critic_features((p, R, p, p, q, q), batch, torch.zeros(2, 9))
    assert features.shape == (2, layout.critic_dim)
    history = {"s": torch.zeros(2, 3, 18), "a_prev": None, "xi": None, "ep_step": torch.zeros(2, 3, dtype=torch.long)}
    trainer = SimpleNamespace(_as_state=lambda x: x, _obs=lambda s, a, xi: s, mdp=mdp)
    result = SuperMimicAlgorithm._initial_observation_history(trainer, history)
    assert result.shape == (2, 3, 18) and torch.equal(result[:, 0], result[:, 2])


def _tail_error_training_case(num_joints):
    from supermimic.learning.algorithms import SuperMimicAlgorithm

    layout = TaskLayout(num_joints, (num_joints - 1, 0), 2)
    trainer = SuperMimicAlgorithm.__new__(SuperMimicAlgorithm)
    trainer.layout = layout
    from functools import partial

    trainer.unflatten = partial(unflatten_state, layout=layout)
    trainer.normalize_xi = partial(normalize_xi, layout=layout)
    trainer.wm = WorldModel(hidden=(16,), layout=layout)
    trainer.cfg = SimpleNamespace(wm_batch_size=1)
    trainer._floor = torch.tensor(layout.wm_error_floor)
    p = torch.zeros(1, 3)
    q = torch.zeros(1, num_joints)
    state = (p, torch.eye(3)[None], p, p, q, q)
    packed = flatten_state(state)
    target = packed.clone()
    target[:, -1] = 1.0
    sample = dict(
        s=packed[:, None],
        s1=target[:, None],
        a=torch.zeros(1, 1, 2),
        a_prev=torch.zeros(1, 1, 2),
        xi=torch.zeros(1, 1, layout.xi_dim),
        mask=torch.ones(1, 1),
    )
    trainer.buffer = SimpleNamespace(size=1, sample_windows=lambda *args: sample)
    return trainer, sample


def test_world_model_tail_state_error_trains_every_joint():
    # A fixed 73-column slice silently drops these errors for larger robots.
    for joints in (5, 29, 30, 37):
        trainer, sample = _tail_error_training_case(joints)
        rollout = trainer._world_model_rollout(sample, 1)
        loss = torch.stack(rollout["losses"]).sum()
        torch.testing.assert_close(loss, torch.tensor(1.0))
        loss.backward()
        assert trainer.wm.net[-1].bias.grad[-1].abs() > 0
        torch.testing.assert_close(rollout["physical_errors"][0], torch.tensor(1 / (15 + 2 * joints)))


def test_world_model_tail_state_error_is_in_diagnostics():
    trainer, _ = _tail_error_training_case(30)
    metrics = trainer.world_model_diagnostics((1,))
    torch.testing.assert_close(metrics["Model/physical_rmse_1"], torch.tensor((1 / 75) ** 0.5))
    assert metrics["Model/running_std_normalized_rmse_1"] > 0


def test_configured_tracking_terms_match_manager_and_recovery_widths():
    from dataclasses import replace

    from supermimic.data.reference import ReferenceState
    from supermimic.envs.mdp import observations, rewards
    from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG

    layout = TaskLayout(5, (3, 0), 1)
    p = torch.zeros(2, 3)
    rotation = torch.eye(3).expand(2, 3, 3)
    q = torch.zeros(2, layout.num_joints)
    state = (p, rotation, p, p, q, q)
    bodies = (p[:, None], rotation[:, None], p[:, None], p[:, None])
    reference = ReferenceState(*state, p, p, *bodies)
    kin = SimpleNamespace(layout=layout, q_lo=q[0] - 1, q_hi=q[0] + 1)
    reward = replace(
        DEFAULT_MDP_CFG.reward,
        w_body_pos=0.2,
        w_body_ori=0.7,
        w_body_linvel=1.3,
        w_body_angvel=0.9,
        w_root_pos=0.4,
        w_root_ori=0.3,
    )
    noise = replace(DEFAULT_MDP_CFG.noise, joint_pos=0.073, relative_orientation=0.12)
    recovery = replace(DEFAULT_MDP_CFG.recovery, position_width=0.11, tilt_width=0.17)
    cfg = replace(DEFAULT_MDP_CFG, reward=reward, noise=noise, recovery=recovery)
    mdp = MDP(kin, SimpleNamespace(kin=kin), q[0], mdp_cfg=cfg)
    assert mdp.cfg is reward
    action = p[:, :2]
    batch = SimpleNamespace(now=reference)
    perfect = mdp.reward(state, batch, action, action, body_state=bodies)
    torch.testing.assert_close(perfect, torch.full_like(perfect, mdp.max_step_reward))
    # Give all six terms different errors so a swapped coefficient is detectable.
    turn = rotation.new_tensor([[1, 0, 0], [0, 0.8, -0.6], [0, 0.6, 0.8]])
    disturbed = (p + 0.12, rotation @ turn, *state[2:])
    displaced = (bodies[0] + 0.04, bodies[1] @ turn @ turn, bodies[2] + 0.2, bodies[3] + 0.6)
    value, terms = mdp.reward(disturbed, batch, action, action, terms=True, body_state=displaced)
    names = ("body_position", "body_orientation", "body_linvel", "body_angvel", "root_position", "root_orientation")
    weights = (0.2, 0.7, 1.3, 0.9, 0.4, 0.3)
    manager = SimpleNamespace(**{key: SimpleNamespace(params={}) for key in (*names, "action_rate", "joint_limit")})
    rewards.bind_reward_terms(manager, reward)
    env = SimpleNamespace(reward_terms=lambda: terms)
    summed = 0
    for name, weight in zip(names, weights, strict=True):
        term = getattr(manager, name)
        assert term.weight == weight
        summed += term.weight * getattr(rewards, name + "_tracking")(env, **term.params)
    torch.testing.assert_close(value, summed * cfg.timing.control_dt)

    height = (reference.p[..., 2] - disturbed[0][..., 2]).abs()
    tilt = (reference.R[..., 2, 2] - disturbed[1][..., 2, 2]).abs()
    expected = 1 - (1 - ((height - reward.term_height) / 0.11).sigmoid()) * (
        1 - ((tilt - reward.term_tilt) / 0.17).sigmoid()
    )
    torch.testing.assert_close(mdp.soft_termination(disturbed, batch), expected)
    assert not torch.equal(mdp.soft_termination(disturbed, batch, tz=0.02, tt=0.04), expected)

    group = SimpleNamespace(
        **{
            key: SimpleNamespace(noise=SimpleNamespace())
            for key in ("joint_pos_residual", "joint_vel", "body_ang_vel", "projected_gravity")
        }
    )
    relative = SimpleNamespace(ref_root_rot6d_in_root=SimpleNamespace(noise=SimpleNamespace()))
    observations.bind_observation_noise(
        SimpleNamespace(supermimic_obs=group, supermimic_relative_orientation=relative), noise
    )
    assert (group.joint_pos_residual.noise.n_min, group.joint_pos_residual.noise.n_max) == (-0.073, 0.073)
    assert relative.ref_root_rot6d_in_root.noise.n_max == 0.12
    assert torch.equal(mdp.obs_noise, noise.vector(layout))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("w_body_pos", -1),
        ("w_body_ori", float("nan")),
        ("w_root_pos", float("inf")),
        ("w_action_rate", 0.1),
        ("w_joint_limit", float("-inf")),
        ("body_pos_std", 0),
        ("root_ori_std", -0.2),
        ("body_angvel_std", float("inf")),
    ],
)
def test_invalid_reward_parameter_is_rejected_at_construction(field, value):
    from supermimic.tasks.tracking.configuration import RewardCfg

    with pytest.raises(ValueError, match=field):
        RewardCfg(**{field: value})


def test_reward_ceiling_allows_disabled_terms_and_rejects_invalid_totals():
    from dataclasses import replace

    from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG, RewardCfg

    single = RewardCfg(
        w_body_pos=0,
        w_body_ori=0,
        w_body_linvel=0,
        w_body_angvel=0,
        w_root_pos=0,
        w_root_ori=0.5,
        w_action_rate=0,
        w_joint_limit=0,
    )
    assert single.max_step_reward(DEFAULT_MDP_CFG.timing) == 0.01
    with pytest.raises(ValueError, match="finite positive sum"):
        replace(single, w_root_ori=0)
    with pytest.raises(ValueError, match="finite positive sum"):
        replace(single, w_root_pos=1e308, w_root_ori=1e308)
