"""Real learning cycle with a deterministic tensor transition fixture, not physics acceptance."""
from functools import partial
from types import SimpleNamespace
import importlib.util
import random
import os
import pytest
import torch
from test_learning_contracts import baseline_module, assert_nested_equal
from mimic_baseline.tasks.supermimic.learning.trainer import Trainer
from mimic_baseline.tasks.supermimic.learning.config import TrainingConfig
from mimic_baseline.tasks.supermimic.learning.replay import ReplayBuffer
from mimic_baseline.tasks.supermimic.learning.networks.factory import build_models
from mimic_baseline.tasks.supermimic.core.mdp import MDP, flatten_state, unflatten_state, normalize_xi
from mimic_baseline.tasks.supermimic.robots.synthetic import write_inputs
from mimic_baseline.tasks.supermimic.robots.registry import get_robot
from mimic_baseline.tasks.supermimic.data.motion import MotionLib

def frozen_trainer():
    old=baseline_module("learning/trainer.py").Trainer
    bases=tuple(getattr(baseline_module("learning/"+file+".py"),name) for file,name in [
        ("world_model_update","WorldModelUpdateMixin"),("policy_update","PolicyUpdateMixin"),
        ("collection","CollectionMixin"),("checkpoint","CheckpointMixin")])
    attrs={k:v for k,v in old.__dict__.items() if k not in ("__dict__","__weakref__")}
    return type("FrozenTrainer",bases,attrs)

class TensorTransitionEnv:
    """Deterministic reset schedule; uses real motion/FK/MDP and learns real tensors."""
    recovery_enabled=False
    def __init__(self,mdp):
        self.mdp=mdp;self.motion=mdp.motion;self.frame=torch.tensor([0,1])
        self.ep_step=torch.zeros(2,dtype=torch.int32)
        self.xi=torch.zeros(2,mdp.layout.xi_dim);self.xi[:,0]=1
        self.a_prev=torch.zeros(2,mdp.layout.action_dim)
        self.default_q=mdp.default_q;self.action_scale=torch.ones(mdp.layout.action_dim)
        actuator=SimpleNamespace(joint_names_expr=[".*"],class_type=type(None),stiffness=40.,damping=2.)
        self.cfg=SimpleNamespace(scene=SimpleNamespace(robot=SimpleNamespace(actuators={"all":actuator})),backend="fixture")
    def state(self):return self.motion.ref_state(self.frame)
    def reference_address(self):return self.motion.clip_id[self.frame],self.frame-self.motion.clip_start[self.motion.clip_id[self.frame]]
    def step(self,action):
        s=flatten_state(self.state());f=self.frame.clone();ep=self.ep_step.clone();prev=self.a_prev.clone()
        self.frame+=1;s1=flatten_state(self.state());self.ep_step+=1
        done=self.ep_step>=torch.tensor([7,9])
        self.ep_step[done]=0;self.frame[done]=0
        self.a_prev=action.clone()
        ids=self.motion.clip_id[f];phase=f-self.motion.clip_start[ids]
        return dict(s=s,s1=s1,a=action,a_prev=prev,xi=self.xi.clone(),f=f,ref_id=ids,
                    ref_phase=phase,scene_id=torch.zeros_like(ids),ep_step=ep,done=done,
                    term=done,r=torch.full((2,),.05))

def make_trainer(tmp_path,cls=Trainer,old_replay=False,device="cpu"):
    paths,urdf,_=write_inputs(tmp_path)
    kin=get_robot("synthetic").kinematics(urdf,device);motion=MotionLib(paths,kin,device)
    mdp=MDP(kin,motion,torch.zeros(5));env=TensorTransitionEnv(mdp)
    cfg=TrainingConfig(robot_name="synthetic",device=device,num_envs=2,iterations=2,
        buffer_steps=32,warmup_steps=16,wm_batch=2,wm_batches=1,policy_batch=2,
        horizon=2,hist=2,goal_frames=2,wm_window=2,critic_epochs=1,critic_minibatches=1,
        actor_relative_orientation=False,newton_velocity_limits=False,log_every=1,
        actuator_type="delayed_pd")
    wm,policy,critic=build_models(cfg,layout=mdp.layout,small_model=True)
    buffer_cls=baseline_module("learning/replay.py").ReplayBuffer if old_replay else ReplayBuffer
    buffer=buffer_cls(32,2,device,layout=mdp.layout)
    records=[]
    logger=SimpleNamespace(log=lambda metrics,iteration:records.append((iteration,{k:v for k,v in metrics.items() if not k.startswith(("Performance/","Memory/"))})))
    trainer=cls(env,buffer,motion,mdp,wm,policy,critic,
                partial(unflatten_state,layout=mdp.layout),partial(normalize_xi,layout=mdp.layout),cfg,logger=logger)
    return trainer,records

def test_cold_path_modules_are_explicit():
    assert importlib.util.find_spec("mimic_baseline.tasks.supermimic.learning.metrics"), "metrics boundary missing"
    from mimic_baseline.tasks.supermimic.learning.checkpoint import atomic_checkpoint
    assert callable(atomic_checkpoint)

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    os.environ.get("SUPERMIMIC_CUDA_PARITY") != "1", reason="opt-in fixed-runtime GPU parity"))])
def test_training_cycle_and_logging_rng_parity(tmp_path, device):
    with torch.device(device):
        results=[]
        for cls,old in [(frozen_trainer(),True),(Trainer,False)]:
            torch.manual_seed(23);random.seed(23)
            t,records=make_trainer(tmp_path,cls,old,device)
            t.train();t._log();t._log(final=True)
            checkpoint=t.checkpoint()
            results.append((checkpoint,records,torch.get_rng_state(),random.getstate(),
                            [p.grad for model in (t.wm,t.policy,t.critic) for p in model.parameters()]))
        assert_nested_equal(results[0],results[1])

def test_resume_and_weights_only_preserve_distinct_semantics(tmp_path):
    torch.manual_seed(41);random.seed(41)
    trained,_=make_trainer(tmp_path);trained.train()
    path=tmp_path/"model_2.pt";trained.save_checkpoint(path)
    saved=torch.load(path,weights_only=False)
    resumed,_=make_trainer(tmp_path);resumed.load_checkpoint(path)
    assert resumed.iteration==2 and resumed.buffer.size==0
    assert_nested_equal(resumed.opt_policy.state_dict(),saved["opt_policy"])
    assert_nested_equal(resumed.wm.state_dict(),saved["wm"])
    assert torch.equal(torch.get_rng_state(),saved["rng"]["torch"])
    fresh,_=make_trainer(tmp_path);rng=torch.get_rng_state().clone()
    fresh.load_weights(path)
    assert fresh.iteration==fresh.optimizer_steps==fresh.buffer.size==0
    assert fresh.opt_policy.state_dict()["state"]=={}
    assert_nested_equal(fresh.policy.state_dict(),saved["policy"])
    assert torch.equal(torch.get_rng_state(),rng)
    resumed.cfg.iterations=3;before=resumed.transitions
    resumed.train()
    assert resumed.iteration==3 and resumed.transitions>=before+2*resumed.cfg.warmup_steps


def test_static_hosts_require_network_members():
    from typing import get_type_hints
    from mimic_baseline.tasks.supermimic.learning.interfaces import CollectionHost, ActorCriticHost
    from mimic_baseline.tasks.supermimic.learning.networks.policy import Policy
    from mimic_baseline.tasks.supermimic.learning.networks.critic import Critic
    assert get_type_hints(CollectionHost)['policy'] is Policy
    assert get_type_hints(ActorCriticHost)['critic'] is Critic
