"""Real learning cycle with a deterministic tensor transition fixture, not physics acceptance."""
from copy import deepcopy
from contextlib import nullcontext
from functools import partial
from importlib import import_module
import numpy as np
from types import SimpleNamespace
import importlib.util
import random
import os
import pytest
import torch
from test_learning_contracts import frozen_imports, assert_nested_equal, PREFIX
from mimic_baseline.tasks.supermimic.learning.trainer import Trainer
class TensorTransitionEnv:
    """Deterministic reset schedule; uses real motion/FK/MDP and learns real tensors."""
    recovery_enabled=False
    def __init__(self,mdp,flatten_state):
        self.flatten_state = flatten_state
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
        s=self.flatten_state(self.state());f=self.frame.clone();ep=self.ep_step.clone();prev=self.a_prev.clone()
        self.frame+=1;s1=self.flatten_state(self.state());self.ep_step+=1
        done=self.ep_step>=torch.tensor([7,9])
        self.ep_step[done]=0;self.frame[done]=0
        self.a_prev=action.clone()
        ids=self.motion.clip_id[f];phase=f-self.motion.clip_start[ids]
        return dict(s=s,s1=s1,a=action,a_prev=prev,xi=self.xi.clone(),f=f,ref_id=ids,
                    ref_phase=phase,scene_id=torch.zeros_like(ids),ep_step=ep,done=done,
                    term=done,r=torch.full((2,),.05))

def make_trainer(tmp_path, *, robot="synthetic", historical=False, device="cpu", saved_config=None):
    # Resolve every production dependency inside the selected package context.
    def module(name):
        return import_module(PREFIX + name)

    paths, urdf, _ = module("robots.synthetic").write_inputs(tmp_path)
    preset = module("robots.registry").get_robot(robot)
    if robot == "g1":
        from test_kinematics import make_urdf
        urdf = make_urdf(tmp_path)
        spec = preset.specification()
        for path in paths:
            with np.load(path) as archive:
                values = dict(archive)
            frames = len(values["joint_pos"])
            values.update(robot_name=spec.robot_id, joint_names=spec.joint_names,
                          body_names=[spec.root_body_name],
                          joint_pos=np.tile(values["joint_pos"][:, 1:2], (1, 29)),
                          joint_vel=np.tile(values["joint_vel"][:, 1:2], (1, 29)))
            np.savez_compressed(path, **values)
    kin = preset.kinematics(urdf, device)
    motion = module("data.motion").MotionLib(paths, kin, device)
    core = module("core.mdp")
    mdp = core.MDP(kin, motion, torch.zeros(len(kin.joint_names)))
    env = TensorTransitionEnv(mdp, core.flatten_state)
    config_type = module("learning.config").TrainingConfig
    cfg=config_type(robot_name=robot,device=device,num_envs=2,iterations=2,
        buffer_steps=32,warmup_steps=16,wm_batch=2,wm_batches=1,policy_batch=2,
        horizon=2,hist=2,goal_frames=2,wm_window=2,critic_epochs=1,critic_minibatches=1,
        actor_relative_orientation=False,newton_velocity_limits=False,log_every=1,
        actuator_type="delayed_pd")
    if saved_config is not None:
        cfg = config_type(**saved_config)
    build_models = module("runtime.configuration").build_models
    wm,policy,critic=build_models(cfg,layout=mdp.layout,small_model=True)
    buffer_cls=module("learning.replay" if historical else "learning.storage").ReplayBuffer
    buffer=buffer_cls(32,2,device,layout=mdp.layout)
    records=[]
    logger=SimpleNamespace(log=lambda metrics,iteration:records.append((iteration,{k:v for k,v in metrics.items() if not k.startswith(("Performance/","Memory/"))})))
    trainer=module("learning.trainer").Trainer(env,buffer,motion,mdp,wm,policy,critic,
                partial(core.unflatten_state,layout=mdp.layout),partial(core.normalize_xi,layout=mdp.layout),cfg,logger=logger)
    return trainer,records

def test_cold_path_modules_are_explicit():
    assert importlib.util.find_spec("mimic_baseline.tasks.supermimic.learning.metrics"), "metrics boundary missing"
    from mimic_baseline.tasks.supermimic.learning.checkpoint import atomic_checkpoint
    assert callable(atomic_checkpoint)

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    os.environ.get("SUPERMIMIC_CUDA_PARITY") != "1", reason="opt-in fixed-runtime GPU parity"))])
@pytest.mark.parametrize("robot", ["synthetic", "g1"])
def test_training_cycle_and_logging_rng_parity(tmp_path, device, robot):
    with torch.device(device):
        results=[]
        for historical in (True, False):
            with frozen_imports() if historical else nullcontext():
                torch.manual_seed(23);random.seed(23)
                t,records=make_trainer(tmp_path,robot=robot,historical=historical,device=device)
                assert t.layout.num_joints == {"g1": 29, "synthetic": 5}[robot]
                initial = [model.state_dict() for model in (t.wm, t.policy, t.critic)]
                initial = deepcopy(initial)
                initial_rng = torch.get_rng_state()
                t.train();t._log();t._log(final=True)
                checkpoint=t.checkpoint()
                assert checkpoint["iteration"] == 2
                assert checkpoint["transitions"] >= t.cfg.num_envs * t.cfg.warmup_steps
                for key in ("opt_wm", "opt_policy", "opt_critic"):
                    steps = [row["step"].item() for row in checkpoint[key]["state"].values()]
                    assert steps and min(steps) == max(steps) == 2

                results.append((initial,initial_rng,checkpoint,records,torch.get_rng_state(),random.getstate(),
                                [p.grad for model in (t.wm,t.policy,t.critic) for p in model.parameters()]))
        assert_nested_equal(results[0],results[1])

def test_resume_and_weights_only_preserve_distinct_semantics(tmp_path):
    torch.manual_seed(41);random.seed(41)
    path=tmp_path/"model_2.pt"
    with frozen_imports():
        trained,_=make_trainer(tmp_path,robot="g1",historical=True);trained.train()
        trained.save_checkpoint(path)
    saved=torch.load(path,weights_only=False)
    assert saved["format"] == "supermimic-g1-v1"
    restored, _ = import_module(PREFIX + "runtime.configuration").restore_run_config(saved, {})
    resumed,_=make_trainer(tmp_path,robot="g1",saved_config=restored);resumed.load_checkpoint(path)
    restored_checkpoint = resumed.checkpoint()
    for key in ("config", "wm", "policy", "critic", "opt_policy", "opt_wm", "opt_critic",
                "optimizer_steps", "transitions", "rng"):
        assert_nested_equal(restored_checkpoint[key], saved[key])
    assert resumed.iteration==2 and resumed.buffer.size==0
    assert torch.equal(torch.get_rng_state(),saved["rng"]["torch"])
    fresh,_=make_trainer(tmp_path,robot="g1",saved_config=restored);rng=torch.get_rng_state().clone()
    fresh.load_weights(path)
    assert fresh.iteration==fresh.optimizer_steps==fresh.buffer.size==0
    for name in ("policy", "critic", "wm"):
        assert getattr(fresh, "opt_" + name).state_dict()["state"] == {}
        assert_nested_equal(getattr(fresh, name).state_dict(), saved[name])
    assert torch.equal(torch.get_rng_state(),rng)
    resumed.cfg.iterations=3;before=resumed.transitions
    resumed.train()
    assert resumed.iteration==3 and resumed.transitions>=before+2*resumed.cfg.warmup_steps


def test_trainer_uses_explicit_algorithm_composition_without_god_protocols():
    assert all("Mixin" not in base.__name__ for base in Trainer.__mro__)
    assert not importlib.util.find_spec(
        "mimic_baseline.tasks.supermimic.learning.interfaces"
    )
