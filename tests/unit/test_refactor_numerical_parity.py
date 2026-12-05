"""Fixed-seed parity fixtures used while moving learning ownership."""

from importlib import import_module

import pytest
import torch
from test_learning_contracts import PREFIX, assert_nested_equal, frozen_imports


def model_snapshot(joints, *, historical=False):
    models = import_module(PREFIX + ("learning.models" if historical else "learning"))
    layout_type = import_module(PREFIX + "contracts.layouts").TaskLayout
    layout = layout_type(29, tuple(range(29)), 14) if joints == 29 else layout_type(5, (3, 0, 4, 1), 6)
    torch.manual_seed(42)
    world_model = models.WorldModel(hidden=(16,), layout=layout)
    policy = models.Policy(layout.obs_dim, layout.goal_dim, hist=2, hidden=(16,), layout=layout)
    critic = models.Critic(layout.critic_dim)
    initial_rng = torch.get_rng_state()
    sample = {
        "policy_obs": torch.randn(2, 2, layout.obs_dim),
        "policy_goal": torch.randn(2, layout.goal_dim),
        "critic_obs": torch.randn(2, layout.critic_dim),
    }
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
    losses = (
        world_model.state_error(next_state, state).square().mean(),
        policy(sample["policy_obs"], sample["policy_goal"])[0].square().mean(),
        critic(sample["critic_obs"]).square().mean(),
    )
    sum(losses).backward()
    networks = (world_model, policy, critic)
    grads = [{k: p.grad for k, p in m.named_parameters()} for m in networks]
    for network_grads in grads:
        computed = [g for g in network_grads.values() if g is not None]
        assert computed and all(torch.isfinite(g).all() for g in computed)
        assert any(g.count_nonzero() for g in computed)
    return (initial_rng, [m.state_dict() for m in networks], losses, grads, torch.get_rng_state())


@pytest.mark.parametrize("joints", [5, 29])
def test_fixed_seed_initialization_and_forward_backward_snapshot(joints):
    with frozen_imports():
        expected = model_snapshot(joints, historical=True)
    assert_nested_equal(expected, model_snapshot(joints))


def test_legacy_flat_config_is_a_round_trip_contract():
    from tests.helpers.checkpoint_fixtures import HistoricalConfig as TrainingConfig

    cfg = TrainingConfig(robot_name="g1", hist=2, goal_frames=3, recovery_enabled=True)
    payload = cfg.as_dict()
    restored = TrainingConfig(**payload)
    assert restored.as_dict() == payload
    assert payload["robot_name"] == "g1"
    assert payload["recovery_enabled"] is True


def test_full_size_g1_factory_default_initialization():
    def snapshot(historical=False):
        from tests.helpers.checkpoint_fixtures import HistoricalConfig, runner_from_config
        cfg = (import_module(PREFIX + "learning.config").TrainingConfig if historical else HistoricalConfig)(robot_name="g1", device="cpu")
        assert cfg.hist == 10 and cfg.actor_relative_orientation
        torch.manual_seed(37)
        if historical:
            networks = import_module(PREFIX + "runtime.configuration").build_g1_models(cfg)
        else:
            layout = import_module(PREFIX + "contracts.layouts").TaskLayout(29, tuple(range(29)), 14)
            networks = import_module(PREFIX + "learning.networks.factory").build_models(runner_from_config(cfg), layout=layout)
        return ([model.state_dict() for model in networks], torch.get_rng_state())

    with frozen_imports():
        expected = snapshot(historical=True)
    assert_nested_equal(expected, snapshot())
