import importlib.util
import sys
from pathlib import Path
from types import ModuleType,SimpleNamespace
import torch
from mimic_baseline.tasks.supermimic.contracts.layouts import TaskLayout


def test_nonprefix_action_partial_reset_and_simulator_binding(monkeypatch):
    class ActionTerm:
        def __init__(self,cfg,env): self.cfg,self._env,self.num_envs,self.device=cfg,env,2,'cpu'
    stub=ModuleType('isaaclab.managers.action_manager');stub.ActionTerm=ActionTerm
    monkeypatch.setitem(sys.modules,'isaaclab.managers.action_manager',stub)
    path=Path(__file__).parents[2]/'source/mimic_baseline/mimic_baseline/tasks/supermimic/envs/mdp/actions.py'
    spec=importlib.util.spec_from_file_location('_generic_action_test',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    layout=TaskLayout(5,(3,0),2)
    command=SimpleNamespace(default_q=torch.arange(5.),joint_ids=torch.tensor([4,2,0,1,3]),layout=layout)
    writes={}
    robot=SimpleNamespace(set_joint_position_target_index=lambda **kw:writes.update(kw))
    env=SimpleNamespace(scene={'robot':robot},command_manager=SimpleNamespace(get_term=lambda _:command),
        xi=torch.full((2,9),.1),action_scale=torch.tensor([2.,3.]))
    term=module.ResidualJointPositionAction(SimpleNamespace(asset_name='robot',action_dim=2),env)
    term.process_actions(torch.ones(2,2))
    torch.testing.assert_close(term._targets,torch.tensor([[3.1,1,2,5.1,4.]]).expand(2,-1))
    torch.testing.assert_close(term.processed_actions,torch.tensor([[5.1,3.1]]).expand(2,-1))
    term.apply_actions();assert torch.equal(writes['joint_ids'],command.joint_ids)
    term.reset(torch.tensor([0]));assert term.raw_actions[0].sum()==0 and term.raw_actions[1].sum()==2
    torch.testing.assert_close(term._targets[0],torch.tensor([.1,1,2,3.1,4.]))


def test_randomization_uses_layout_and_preserves_draw_order():
    from mimic_baseline.tasks.supermimic.envs.randomization import EpisodeRandomization
    for n in (5,29):
        obj=EpisodeRandomization.__new__(EpisodeRandomization)
        obj.layout=TaskLayout(n,tuple(range(n)),2);obj.xi=torch.zeros(3,n+4)
        obj.device='cpu';obj.eval_mode=False
        obj._apply_material=lambda ids:None;obj._apply_torso_com=lambda ids:None
        torch.manual_seed(123);obj.resample(torch.tensor([0,2]));after=torch.get_rng_state()
        torch.manual_seed(123)
        expected=torch.zeros(2,n+4)
        expected[:,0]=torch.empty(2).uniform_(.3,1.2)
        expected[:,1:1+n]=torch.empty(2,n).uniform_(-.01,.01)
        offsets=torch.empty(2,3).uniform_()
        offsets[:,0].mul_(.05).add_(-.025)
        offsets[:,1:].mul_(.1).add_(-.05)
        expected[:,1+n:]=offsets
        assert torch.equal(obj.xi[[0,2]],expected)
        assert torch.equal(after,torch.get_rng_state())
        assert obj.xi[1].count_nonzero()==0


def test_registry_is_explicit_and_robot_specs_are_separate():
    import pytest
    from mimic_baseline.tasks.supermimic.robots.registry import get_robot
    g1=get_robot('g1').specification();rx=get_robot('rx_p2').specification()
    assert len(g1.action_indices)==29 and len(rx.action_indices)==27
    assert rx.fixed_joint_positions==(('neck_yaw_joint',0.0),('neck_pitch_joint',0.0))
    with pytest.raises(ValueError,match='Unknown robot'): get_robot('pelvis')


def test_injected_mdp_rejects_same_width_different_joint_or_goal_order():
    import pytest
    from dataclasses import replace
    from mimic_baseline.tasks.supermimic.contracts.robot import RobotSpec
    from mimic_baseline.tasks.supermimic.runtime import configuration
    spec = RobotSpec('tiny', ('a', 'b'), ('a', 'b'), 'root', ('root',))
    layout = TaskLayout(2, (0, 1), 1)
    motion = SimpleNamespace(kin=SimpleNamespace(spec=spec), layout=layout)
    mdp = SimpleNamespace(kin=SimpleNamespace(spec=spec), layout=layout)
    configuration.validate_mdp_contract(mdp, motion)
    for changed in (
        SimpleNamespace(kin=SimpleNamespace(spec=replace(spec, joint_names=('b', 'a'))), layout=layout),
        SimpleNamespace(kin=SimpleNamespace(spec=spec), layout=TaskLayout(2, (0, 1), 1, (1, 0))),
    ):
        with pytest.raises(ValueError, match='contract'):
            configuration.validate_mdp_contract(changed, motion)
