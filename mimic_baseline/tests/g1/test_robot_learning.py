from types import SimpleNamespace
import torch
from mimic_baseline.tasks.supermimic.contracts.layouts import TaskLayout
from mimic_baseline.tasks.supermimic.core.mdp import MDP, flatten_state, unflatten_state, normalize_xi
from mimic_baseline.tasks.supermimic.learning.models import WorldModel, Policy
from mimic_baseline.tasks.supermimic.learning.replay import ReplayBuffer


def test_small_robot_learning_forward_backward_and_replay():
    layout = TaskLayout(5, (3, 0), 2)
    p = torch.zeros(2, 3)
    q = torch.randn(2, 5, requires_grad=True)
    state = (p, torch.eye(3).expand(2,3,3), p, p, q, q * .1)
    packed = flatten_state(state)
    restored = unflatten_state(packed, layout=layout)
    assert torch.equal(restored[4], q)
    xi = torch.zeros(2, layout.xi_dim)
    normalized = normalize_xi(xi, layout=layout)
    kin = SimpleNamespace(joint_names=tuple('abcde'), action_indices=(3,0), action_dim=2,
                          tracked_body_names=('root','tip'),q_lo=-torch.ones(5),q_hi=torch.ones(5))
    mdp = MDP(kin, SimpleNamespace(kin=kin), torch.zeros(5))
    obs = mdp.obs(state, torch.zeros(2,2), xi)
    assert obs.shape == (2,18)
    wm = WorldModel(hidden=(16,), layout=layout)
    assert wm.in_dim == 23+4+9 and wm.out_dim == 25
    action = torch.randn(2,2,requires_grad=True)
    next_state = wm.step(state, action, action, normalized)
    loss = wm.state_error(next_state,state).square().sum()
    loss.backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(action.grad).all()
    policy = Policy(layout.obs_dim,layout.goal_dim,hist=1,hidden=(16,),layout=layout)
    assert policy.decoder[-1].out_features == 2
    replay = ReplayBuffer(4,2,'cpu',layout=layout)
    assert replay.data['s'].shape == (4,2,25)
    assert replay.data['xi'].shape == (4,2,9)


def test_explicit_g1_layout_is_numerically_identical():
    layout = TaskLayout(29,tuple(range(29)),14)
    torch.manual_seed(71)
    old = WorldModel(hidden=(16,),action_dim=29)
    torch.manual_seed(71)
    new = WorldModel(hidden=(16,),layout=layout)
    for key,value in old.state_dict().items():
        assert torch.equal(value,new.state_dict()[key]), key
    assert layout.wm_error_floor[-29:] == (0.05,)*29
