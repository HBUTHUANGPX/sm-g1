"""Exact frozen-revision network initialization, numerical and RNG contracts."""

import importlib
import importlib.util

import pytest
import torch
from test_learning_contracts import assert_nested_equal, baseline_module, frozen_imports

from supermimic import learning as models


def test_canonical_network_modules_available():
    assert importlib.util.find_spec("supermimic.learning.networks"), "network ownership package missing"
    for name in ("normalization", "mlp", "factory"):
        importlib.import_module("supermimic.learning.networks." + name)


def network_constructors(joints, hist):
    from supermimic.contracts.layouts import TaskLayout

    layout = TaskLayout(joints, (joints - 1, 0), 2)
    return layout, {
        "WorldModel": dict(layout=layout, hidden=(16,)),
        "Policy": dict(obs_dim=layout.obs_dim, goal_dim=layout.goal_dim, hist=hist, layout=layout, hidden=(16,)),
        "Critic": dict(in_dim=layout.critic_dim),
    }


@pytest.mark.parametrize("joints", [5, 29, 30, 37])
@pytest.mark.parametrize("hist", [1, 2, 10])
def test_network_relocation_preserves_initialization_parameter_order_forward_backward(joints, hist):
    old = baseline_module("learning/models.py")
    with frozen_imports():
        old_layout, expected_args = network_constructors(joints, hist)
    layout, actual_args = network_constructors(joints, hist)
    assert type(layout) is not type(old_layout)
    assert_nested_equal(old_layout.signature(), layout.signature())
    for name in actual_args:
        with frozen_imports():
            torch.manual_seed(713)
            a = getattr(old, name)(**expected_args[name])
            rng = torch.get_rng_state()
        torch.manual_seed(713)
        b = getattr(models, name)(**actual_args[name])
        assert torch.equal(rng, torch.get_rng_state())
        assert list(dict(a.named_parameters())) == list(dict(b.named_parameters()))
        assert_nested_equal(a.state_dict(), b.state_dict())
        b.load_state_dict(a.state_dict(), strict=True)
        if name == "Policy":
            inputs = (torch.randn(2, hist, layout.obs_dim), torch.randn(2, layout.goal_dim))

            def f(m):
                return m(*inputs)
        elif name == "Critic":
            inputs = torch.randn(2, layout.critic_dim)

            def f(m):
                return m(inputs)
        else:
            p = torch.randn(2, 3)
            R = torch.eye(3).expand(2, 3, 3)
            q = torch.randn(2, joints)
            S = (p, R, p, p, q, q)
            action = torch.randn(2, 2)
            xi = torch.randn(2, layout.xi_dim)

            def f(m):
                return torch.cat([v.flatten(1) for v in m.step(S, action, action, xi)], -1)

        with frozen_imports():
            torch.manual_seed(914)
            oa = f(a)
            oa.square().sum().backward()
            rng = torch.get_rng_state()
        torch.manual_seed(914)
        ob = f(b)
        ob.square().sum().backward()
        assert torch.equal(oa, ob) and torch.equal(rng, torch.get_rng_state())
        for pa, pb in zip(a.parameters(), b.parameters()):
            assert_nested_equal(pa.grad, pb.grad)


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("RunningNorm", dict(dim=7)),
        ("RecurrentWorldModel", dict(hidden=(16,))),
        ("DepthPolicy", dict(obs_dim=64, goal_dim=73, hist=2, hidden=(16,))),
        ("HeightCritic", dict(base_in_dim=12, scan_dim=25)),
    ],
)
def test_retained_derived_models_and_old_state_dict_load_strictly(name, kwargs):
    old = baseline_module("learning/models.py")
    with frozen_imports():
        torch.manual_seed(1)
        a = getattr(old, name)(**kwargs)
        rng = torch.get_rng_state()
    if name in {"RecurrentWorldModel", "DepthPolicy"}:
        from supermimic.contracts.layouts import TaskLayout

        kwargs = dict(kwargs, layout=TaskLayout(29, tuple(range(27)), 14))
    torch.manual_seed(1)
    b = getattr(models, name)(**kwargs)
    assert torch.equal(rng, torch.get_rng_state())
    assert_nested_equal(a.state_dict(), b.state_dict())
    b.load_state_dict(a.state_dict(), strict=True)
    if name == "RunningNorm":
        x = torch.randn(4, 7)
        a.update(x)
        b.update(x)
        assert torch.equal(a(x), b(x))
        return

    assert b.__class__.__module__.endswith(".modules.perception.modules")
    if name == "HeightCritic":
        inputs = (torch.randn(2, b.in_dim),)
    elif name == "DepthPolicy":
        inputs = (torch.randn(2, 2, 64), torch.randn(2, 73), torch.rand(2, 40, 40))
    else:
        pos = torch.randn(2, 3)
        joints = torch.randn(2, b.layout.num_joints)
        state = (pos, torch.eye(3).expand(2, 3, 3), pos, pos, joints, joints)
        action = torch.randn(2, b.action_dim)
        inputs = (state, action, action, torch.randn(2, b.layout.xi_dim), torch.randn(2, b.feature_dim))

    def snapshot(model):
        torch.manual_seed(348)
        if name == "RecurrentWorldModel":
            state, driver = model.step(*inputs)
            output = torch.cat([tensor.flatten(1) for tensor in (*state, driver)], dim=-1)
        else:
            output = model(*inputs)
        output.square().mean().backward()
        gradients = {key: param.grad for key, param in model.named_parameters()}
        assert all(grad is not None and grad.isfinite().all() for grad in gradients.values())
        assert any(grad.count_nonzero() for grad in gradients.values())
        return output, gradients, torch.get_rng_state()

    with frozen_imports():
        expected = snapshot(a)
    assert_nested_equal(expected, snapshot(b))


def test_recurrent_model_splits_driver_after_requested_layout():
    from supermimic.contracts.layouts import TaskLayout

    layout = TaskLayout(5, (3, 0), 2)
    model = models.RecurrentWorldModel(hidden=(16,), layout=layout)
    p = torch.zeros(2, 3)
    q = torch.zeros(2, layout.num_joints)
    state = (p, torch.eye(3).expand(2, 3, 3), p, p, q, q)
    a = torch.zeros(2, layout.action_dim)
    next_state, driver = model.step(state, a, a, torch.zeros(2, layout.xi_dim), torch.zeros(2, model.feature_dim))
    assert model.out_norm.mean.numel() == layout.state_dim
    assert next_state[-1].shape == q.shape
    assert driver.shape == (2, model.driver_dim)
