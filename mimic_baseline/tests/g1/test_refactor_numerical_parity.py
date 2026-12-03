"""Fixed-seed parity fixtures used while moving learning ownership."""

import torch

from test_learning_contracts import assert_nested_equal
from mimic_baseline.tasks.supermimic.contracts.layouts import TaskLayout
from mimic_baseline.tasks.supermimic.learning import models


def _model_snapshot(layout):
    torch.manual_seed(42)
    world_model = models.WorldModel(hidden=(16,), layout=layout)
    policy = models.Policy(layout.obs_dim, layout.goal_dim, hist=2, hidden=(16,), layout=layout)
    critic = models.Critic(layout.critic_dim)
    params = {
        "world_model": world_model.state_dict(),
        "policy": policy.state_dict(),
        "critic": critic.state_dict(),
    }
    sample = {
        "policy_obs": torch.randn(2, 2, layout.obs_dim),
        "policy_goal": torch.randn(2, layout.goal_dim),
        "critic_obs": torch.randn(2, layout.critic_dim),
    }
    return params, sample


def test_fixed_seed_initialization_and_forward_backward_snapshot():
    layout = TaskLayout(29, tuple(range(29)), 14)
    first, sample = _model_snapshot(layout)
    torch.manual_seed(42)
    world_model = models.WorldModel(hidden=(16,), layout=layout)
    policy = models.Policy(layout.obs_dim, layout.goal_dim, hist=2, hidden=(16,), layout=layout)
    critic = models.Critic(layout.critic_dim)
    assert list(first["world_model"]) == list(world_model.state_dict())
    assert list(first["policy"]) == list(policy.state_dict())
    assert list(first["critic"]) == list(critic.state_dict())
    assert_nested_equal(first["world_model"], world_model.state_dict())
    assert_nested_equal(first["policy"], policy.state_dict())
    assert_nested_equal(first["critic"], critic.state_dict())
    torch.manual_seed(123)
    p = torch.randn(2, 3)
    R = torch.eye(3).expand(2, 3, 3).clone()
    v = torch.randn(2, 3)
    w = torch.randn(2, 3)
    q = torch.randn(2, layout.num_joints)
    qd = torch.randn(2, layout.num_joints)
    state = (p, R, v, w, q, qd)
    action = torch.randn(2, layout.action_dim)
    xi = torch.randn(2, layout.xi_dim)
    next_state = world_model.step(state, action, action, xi)
    loss = (
        world_model.state_error(next_state, state).square().mean()
        + policy(sample["policy_obs"], sample["policy_goal"])[0].square().mean()
        + critic(sample["critic_obs"]).square().mean()
    )
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for m in (world_model, policy, critic) for p in m.parameters())


def test_legacy_flat_config_is_a_round_trip_contract():
    from mimic_baseline.tasks.supermimic.learning.config import TrainingConfig

    cfg = TrainingConfig(robot_name="g1", hist=2, goal_frames=3, recovery_enabled=True)
    payload = cfg.as_dict()
    restored = TrainingConfig(**payload)
    assert restored.as_dict() == payload
    assert payload["robot_name"] == "g1"
    assert payload["recovery_enabled"] is True
