from types import SimpleNamespace
import torch
from mimic_baseline.tasks.supermimic.contracts.layouts import TaskLayout
from mimic_baseline.tasks.supermimic.core.mdp import MDP, flatten_state, unflatten_state, normalize_xi
from mimic_baseline.tasks.supermimic.learning.models import WorldModel, Policy
from mimic_baseline.tasks.supermimic.learning.storage import ReplayBuffer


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


def test_small_robot_critic_and_history_noise():
    from mimic_baseline.tasks.supermimic.data.reference import ReferenceState,ReferenceBatch,ReferenceExpiry
    from mimic_baseline.tasks.supermimic.learning.algorithms.operations.actor_critic import ActorCriticOps
    from functools import partial
    layout=TaskLayout(5,(3,0),2)
    p=torch.zeros(2,3);R=torch.eye(3).expand(2,3,3);q=torch.zeros(2,5)
    kin=SimpleNamespace(joint_names=tuple('abcde'),action_indices=(3,0),action_dim=2,
        tracked_body_names=('root','tip'),q_lo=-torch.ones(5),q_hi=torch.ones(5))
    bodies=(p[:,None].expand(-1,2,-1),R[:,None].expand(-1,2,-1,-1),p[:,None].expand(-1,2,-1),p[:,None].expand(-1,2,-1))
    kin.forward=lambda *args:bodies
    mdp=MDP(kin,SimpleNamespace(kin=kin),q[0])
    ref=ReferenceState(p,R,p,p,q,q,p,p,*bodies)
    batch=ReferenceBatch(ref,None,torch.ones(2,dtype=torch.bool),ReferenceExpiry(None,None,None),action_dim=2)
    features=mdp.critic_features((p,R,p,p,q,q),batch,torch.zeros(2,9))
    assert features.shape==(2,layout.critic_dim)
    history={'s':torch.zeros(2,3,18),'a_prev':None,'xi':None,'ep_step':torch.zeros(2,3,dtype=torch.long)}
    trainer=SimpleNamespace(_as_state=lambda x:x,_obs=lambda s,a,xi:s,mdp=mdp)
    result=ActorCriticOps._initial_observation_history(trainer,history)
    assert result.shape==(2,3,18) and torch.equal(result[:,0],result[:,2])

def _tail_error_training_case(num_joints):
    from mimic_baseline.tasks.supermimic.learning.trainer import Trainer
    layout = TaskLayout(num_joints, (num_joints - 1, 0), 2)
    trainer = Trainer.__new__(Trainer)
    trainer.layout = layout
    from functools import partial
    trainer.unflatten = partial(unflatten_state, layout=layout)
    trainer.normalize_xi = partial(normalize_xi, layout=layout)
    trainer.wm = WorldModel(hidden=(16,), layout=layout)
    trainer.perception = None
    trainer.recurrent = False
    trainer.cfg = SimpleNamespace(buffer_steps=1, wm_batch=1)
    trainer._floor = torch.tensor(layout.wm_error_floor)
    p = torch.zeros(1, 3)
    q = torch.zeros(1, num_joints)
    state = (p, torch.eye(3)[None], p, p, q, q)
    packed = flatten_state(state)
    target = packed.clone()
    target[:, -1] = 1.0
    sample = dict(s=packed[:, None], s1=target[:, None],
                  a=torch.zeros(1, 1, 2), a_prev=torch.zeros(1, 1, 2),
                  xi=torch.zeros(1, 1, layout.xi_dim), mask=torch.ones(1, 1))
    trainer.buffer = SimpleNamespace(size=1, sample_windows=lambda *args: sample)
    return trainer, sample


def test_world_model_tail_state_error_trains_every_joint():
    # A fixed 73-column slice silently drops these errors for larger robots.
    for joints in (5, 29, 30, 37):
        trainer, sample = _tail_error_training_case(joints)
        rollout = trainer._world_model_rollout(sample, 1)
        loss = torch.stack(rollout['losses']).sum()
        torch.testing.assert_close(loss, torch.tensor(1.0))
        loss.backward()
        assert trainer.wm.net[-1].bias.grad[-1].abs() > 0
        torch.testing.assert_close(rollout['physical_errors'][0],
                                   torch.tensor(1 / (15 + 2 * joints)))


def test_world_model_tail_state_error_is_in_diagnostics():
    trainer, _ = _tail_error_training_case(30)
    metrics = trainer.world_model_diagnostics((1,))
    torch.testing.assert_close(metrics['Model/physical_rmse_1'],
                               torch.tensor((1 / 75) ** .5))
    assert metrics['Model/running_std_normalized_rmse_1'] > 0
