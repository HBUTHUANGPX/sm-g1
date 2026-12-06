"""Real learning cycle with a deterministic tensor transition fixture, not physics acceptance."""

import importlib.util
import os
import random
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_learning_contracts import PREFIX, assert_nested_equal, frozen_imports

from supermimic.learning.runners.model_based_runner import ModelBasedRunner as Trainer


class TensorTransitionEnv:
    """Deterministic reset schedule; uses real motion/FK/MDP and learns real tensors."""

    def __init__(self, mdp, flatten_state):
        self.recovery_enabled = mdp.recovery_enabled
        self.flatten_state = flatten_state
        self.mdp = mdp
        self.motion = mdp.motion
        self.frame = torch.tensor([0, 1])
        self.ep_step = torch.zeros(2, dtype=torch.int32)
        self.xi = torch.zeros(2, mdp.layout.xi_dim)
        self.xi[:, 0] = 1
        self.a_prev = torch.zeros(2, mdp.layout.action_dim)
        self.default_q = mdp.default_q
        self.action_scale = torch.ones(mdp.layout.action_dim)
        actuator = SimpleNamespace(joint_names_expr=[".*"], class_type=type(None), stiffness=40.0, damping=2.0)
        self.cfg = SimpleNamespace(
            scene=SimpleNamespace(robot=SimpleNamespace(actuators={"all": actuator})), backend="fixture"
        )

    def state(self):
        state = self.motion.ref_state(self.frame)
        if not self.recovery_enabled:
            return state
        # Tilt measured roots relative to playback; the orientation channel then
        # carries a real offset during collection, fitting, and actor rollout.
        tilt = state[1].new_tensor([[1.0, 0.0, 0.0], [0.0, 0.8, -0.6], [0.0, 0.6, 0.8]])
        return (state[0], state[1] @ tilt, *state[2:])

    def observe(self):
        from supermimic.learning.env.vec_env import ObservationBatch

        return ObservationBatch(self.state(), self.a_prev, self.xi, self.ep_step)

    def set_action_limit(self, value):
        self.action_limit = value

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        assert state == {}

    def reference_address(self):
        return self.motion.clip_id[self.frame], self.frame - self.motion.clip_start[self.motion.clip_id[self.frame]]

    def reference_batch(self):
        return self.mdp.reference.sample(*self.reference_address())

    def step(self, action):
        s = self.flatten_state(self.state())
        f = self.frame.clone()
        ep = self.ep_step.clone()
        prev = self.a_prev.clone()
        self.frame += 1
        s1 = self.flatten_state(self.state())
        self.ep_step += 1
        done = self.ep_step >= torch.tensor([13, 15] if self.recovery_enabled else [7, 9])
        self.ep_step[done] = 0
        self.frame[done] = 0
        self.a_prev = action.clone()
        ids = self.motion.clip_id[f]
        phase = f - self.motion.clip_start[ids]
        transition = dict(
            s=s,
            s1=s1,
            a=action,
            a_prev=prev,
            xi=self.xi.clone(),
            f=f,
            ref_id=ids,
            ref_phase=phase,
            scene_id=torch.zeros_like(ids),
            ep_step=ep,
            done=done,
            term=done,
            r=torch.full((2,), 0.05),
        )
        if self.recovery_enabled:
            transition["recovery_role"] = torch.tensor([True, False])
        return transition


def g1_fixture_urdf(directory, spec):
    # A generic articulated chain with the selected G1 contract's names.
    import xml.etree.ElementTree as ET

    robot = ET.Element("robot", name="g1")
    parent = spec.root_body_name
    ET.SubElement(robot, "link", name=parent)
    children = [body for body in spec.tracked_body_names if body != parent]
    for i, joint_name in enumerate(spec.joint_names):
        child = children[i] if i < len(children) else f"extra_{i}"
        ET.SubElement(robot, "link", name=child)
        joint = ET.SubElement(robot, "joint", name=joint_name, type="revolute")
        ET.SubElement(joint, "parent", link=parent)
        ET.SubElement(joint, "child", link=child)
        ET.SubElement(joint, "axis", xyz="0 0 1")
        ET.SubElement(joint, "origin", xyz="0.1 0 0")
        ET.SubElement(joint, "limit", lower="-3", upper="3", effort="10", velocity="10")
        parent = child
    path = directory / "g1.urdf"
    ET.ElementTree(robot).write(path)
    return path


def make_trainer(
    tmp_path,
    *,
    robot="synthetic",
    historical=False,
    device="cpu",
    saved_config=None,
    small_model=True,
    recovery=False,
    mdp_cfg=None,
    sensor_factory=None,
    sensor_arch=None,
    actor=None,
):
    # Resolve every production dependency inside the selected package context.
    def module(name):
        return import_module(PREFIX + name)

    paths, urdf, _ = module("robots.synthetic" if historical else "robots.synthetic.data").write_inputs(tmp_path)
    preset = module("robots.registry").get_robot(robot)
    if robot in ("g1", "rx_p2"):
        spec = preset.specification()
        urdf = g1_fixture_urdf(tmp_path, spec)
        for path in paths:
            with np.load(path) as archive:
                values = dict(archive)
            values.update(
                robot_name=spec.robot_id,
                joint_names=spec.joint_names,
                body_names=[spec.root_body_name],
                joint_pos=np.tile(values["joint_pos"][:, 1:2], (1, 29)),
                joint_vel=np.tile(values["joint_vel"][:, 1:2], (1, 29)),
            )
            np.savez_compressed(path, **values)
    kin = preset.kinematics(urdf, device)
    motion = module("data.motion").MotionLib(paths, kin, device)
    core = module("core.mdp" if historical else "tasks.tracking.mdp")
    if historical:
        config_type = module("learning.config").TrainingConfig
    else:
        from tests.helpers.checkpoint_fixtures import HistoricalConfig
        config_type = HistoricalConfig
    cfg = config_type(
        robot_name=robot,
        device=device,
        num_envs=2,
        iterations=2,
        buffer_steps=32,
        warmup_steps=16,
        wm_batch=2,
        wm_batches=1,
        policy_batch=2,
        horizon=2,
        wm_window=2,
        critic_epochs=1,
        critic_minibatches=1,
        recovery_enabled=recovery,
        newton_velocity_limits=False,
        log_every=1,
        actuator_type="delayed_pd",
    )
    if not recovery:
        cfg.hist = cfg.goal_frames = 2
        cfg.actor_relative_orientation = False
    if saved_config is not None:
        cfg = config_type(**saved_config)
    mdp = core.MDP(
        kin,
        motion,
        torch.zeros(len(kin.joint_names)),
        recovery_enabled=cfg.recovery_enabled,
        **({"mdp_cfg": mdp_cfg} if mdp_cfg is not None else {}),
    )
    env = TensorTransitionEnv(mdp, core.flatten_state)
    if historical:
        build_models = module("runtime.configuration").build_models
    else:
        from tests.helpers.checkpoint_fixtures import build_fixture_models as build_models
    wm, policy, critic = build_models(
        cfg, layout=mdp.layout, small_model=small_model, **({"actor": actor} if actor else {})
    )
    buffer_cls = module("learning.replay" if historical else "learning.storage").ReplayBuffer
    buffer = buffer_cls(32, 2, device, layout=mdp.layout, recovery_enabled=cfg.recovery_enabled)
    records = []
    logger = SimpleNamespace(
        log=lambda metrics, iteration: records.append(
            (iteration, {k: v for k, v in metrics.items() if not k.startswith(("Performance/", "Memory/"))})
        )
    )
    options = {}
    if sensor_factory is not None:
        wm, policy, critic, buffer, env, options = sensor_factory(
            module,
            historical,
            cfg,
            mdp,
            env,
            sensor_arch,
        )
    if historical:
        trainer = module("learning.trainer").Trainer(
            env,
            buffer,
            motion,
            mdp,
            wm,
            policy,
            critic,
            partial(core.unflatten_state, layout=mdp.layout),
            partial(core.normalize_xi, layout=mdp.layout),
            cfg,
            logger=logger,
            provenance={"small_model": small_model},
            **options,
        )
    else:
        from dataclasses import fields

        from supermimic.learning.algorithms.supermimic_perception import PerceptionCfg
        from supermimic.learning.runners.model_based_runner import ModelBasedRunner
        from supermimic.runtime.configuration import DataCfg, ExecutionCfg, RunConfig, TaskCfg
        from supermimic.runtime.training import training_components
        from tests.helpers.checkpoint_fixtures import runner_from_config

        runner = runner_from_config(cfg, small_model=small_model)
        if actor is not None:
            runner.actor = actor
        perception_cfg = (
            PerceptionCfg(**{f.name: getattr(cfg, f.name) for f in fields(PerceptionCfg)})
            if cfg.perception else None
        )
        run = RunConfig(
            TaskCfg(**{f.name: getattr(cfg, f.name) for f in fields(TaskCfg)}),
            runner, DataCfg(), ExecutionCfg("ovphysx", small_model), perception=perception_cfg,
        )
        if mdp_cfg is not None:
            run.mdp = mdp_cfg
        components = training_components(
            env, buffer, mdp, wm, policy, critic,
            partial(core.unflatten_state, layout=mdp.layout),
            partial(core.normalize_xi, layout=mdp.layout),
            run, logger=logger, provenance={"small_model": small_model}, **options,
        )
        trainer = ModelBasedRunner(*components)
    return trainer, records


def test_cold_path_modules_are_explicit():
    assert importlib.util.find_spec("supermimic.learning.utils.logger"), "metrics boundary missing"
    from supermimic.learning.utils.checkpoint import atomic_checkpoint

    assert callable(atomic_checkpoint)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                os.environ.get("SUPERMIMIC_CUDA_PARITY") != "1", reason="opt-in fixed-runtime GPU parity"
            ),
        ),
    ],
)
@pytest.mark.parametrize("robot,recovery", [("synthetic", False), ("g1", False), ("g1", True)])
def test_training_cycle_and_logging_rng_parity(tmp_path, device, robot, recovery):
    with torch.device(device):
        results = []
        for historical in (True, False):
            with frozen_imports() if historical else nullcontext():
                torch.manual_seed(23)
                random.seed(23)
                t, records = make_trainer(
                    tmp_path, robot=robot, historical=historical, device=device, recovery=recovery
                )
                algorithm = t if historical else t.algorithm
                if recovery:
                    assert algorithm.cfg.hist == algorithm.cfg.goal_frames == 10
                    assert algorithm.policy.relative_orientation_dim and algorithm.cfg.recovery_enabled
                assert algorithm.layout.num_joints == {"g1": 29, "synthetic": 5}[robot]
                initial = [model.state_dict() for model in (algorithm.wm, algorithm.policy, algorithm.critic)]
                initial = deepcopy(initial)
                initial_rng = torch.get_rng_state()
                t.train()
                log = t._log if historical else t.log
                log()
                log(final=True)
                checkpoint = (
                    t.checkpoint() if historical else t.checkpointer.checkpoint(t.iteration, t.step_accumulator)
                )
                assert checkpoint["iteration"] == 2
                assert checkpoint["transitions"] >= algorithm.cfg.num_envs * (
                    t.cfg.warmup_steps if historical else t.cfg.replay.warmup_steps
                )
                for key in ("opt_wm", "opt_policy", "opt_critic"):
                    steps = [row["step"].item() for row in checkpoint[key]["state"].values()]
                    assert steps and min(steps) == max(steps) == 2

                results.append(
                    (
                        initial,
                        initial_rng,
                        checkpoint,
                        records,
                        torch.get_rng_state(),
                        random.getstate(),
                        [
                            p.grad
                            for model in (algorithm.wm, algorithm.policy, algorithm.critic)
                            for p in model.parameters()
                        ],
                    )
                )
        assert_nested_equal(results[0], results[1])


def test_resume_and_weights_only_preserve_distinct_semantics(tmp_path):
    torch.manual_seed(41)
    random.seed(41)
    path = tmp_path / "model_2.pt"
    with frozen_imports():
        trained, _ = make_trainer(tmp_path, robot="g1", historical=True)
        trained.train()
        trained.save_checkpoint(path)
    saved = torch.load(path, weights_only=False)
    assert saved["format"] == "supermimic-g1-v1"
    assert saved["provenance"]["small_model"] is True
    restored, small_model = import_module(PREFIX + "runtime.configuration").restore_run_config(saved, {})
    assert small_model is True
    resumed, _ = make_trainer(tmp_path, robot="g1", saved_config=restored, small_model=small_model)
    resumed.load_checkpoint(path)
    restored_checkpoint = resumed.checkpointer.checkpoint(resumed.iteration, resumed.step_accumulator)
    for key in (
        "config",
        "wm",
        "policy",
        "critic",
        "opt_policy",
        "opt_wm",
        "opt_critic",
        "optimizer_steps",
        "transitions",
        "rng",
    ):
        assert_nested_equal(restored_checkpoint[key], saved[key])
    assert resumed.iteration == 2 and resumed.algorithm.buffer.size == 0
    assert torch.equal(torch.get_rng_state(), saved["rng"]["torch"])
    fresh, _ = make_trainer(tmp_path, robot="g1", saved_config=restored, small_model=small_model)
    rng = torch.get_rng_state().clone()
    fresh.checkpointer.load_weights(path)
    assert fresh.iteration == fresh.algorithm.optimizer_steps == fresh.algorithm.buffer.size == 0
    for name in ("policy", "critic", "wm"):
        assert getattr(fresh.algorithm, "opt_" + name).state_dict()["state"] == {}
        assert_nested_equal(getattr(fresh.algorithm, name).state_dict(), saved[name])
    assert torch.equal(torch.get_rng_state(), rng)
    resumed.cfg.iterations = 3
    before = resumed.algorithm.transitions
    resumed.train()
    assert resumed.iteration == 3 and resumed.algorithm.transitions >= before + 2 * resumed.cfg.replay.warmup_steps


def test_trainer_uses_explicit_algorithm_composition_without_god_protocols():
    assert all("Mixin" not in base.__name__ for base in Trainer.__mro__)
    assert not importlib.util.find_spec("supermimic.learning.interfaces")


def test_custom_reward_scale_reaches_collection_and_bootstrap(tmp_path):
    from dataclasses import replace

    from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG

    reward = replace(DEFAULT_MDP_CFG.reward, w_body_pos=6.0)
    mdp_cfg = replace(DEFAULT_MDP_CFG, reward=reward)
    trainer, logs = make_trainer(tmp_path, mdp_cfg=mdp_cfg)
    trainer.algorithm.cfg = replace(trainer.algorithm.cfg, horizon=1, bound_bootstrap_value=True)
    ceiling = reward.max_step_reward(mdp_cfg.timing)
    assert ceiling == 0.2
    upper = ceiling / (1 - trainer.algorithm.cfg.gamma)
    torch.testing.assert_close(trainer.algorithm._bootstrap_value(torch.tensor([upper * 2])), torch.tensor([upper]))
    trainer.train()
    records = [row for _, row in logs if "Train/reward" in row]
    assert records
    for row in records:
        assert row["Train/reward"] == pytest.approx(0.05 / ceiling)
        assert row["Training/bootstrap_upper_bound"] == pytest.approx(upper)
    actor_rows = [row for _, row in logs if "Actor/reward_return" in row]
    assert actor_rows
    for row in actor_rows:
        assert row["Tracking/imagined_return"] == pytest.approx(row["Actor/reward_return"] / ceiling)


def test_compatibility_checkpoint_preserves_live_reward_thresholds(tmp_path):
    from dataclasses import replace

    from supermimic.runtime.configuration import checkpoint_runtime
    from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG

    reward = replace(DEFAULT_MDP_CFG.reward, term_height=0.3, term_tilt=0.6)
    mdp = replace(DEFAULT_MDP_CFG, reward=reward)
    trainer, _ = make_trainer(tmp_path, mdp_cfg=mdp)
    path = tmp_path / "thresholds.pt"
    trainer.save_checkpoint(path)
    saved = torch.load(path, weights_only=False)
    assert list(saved["config"]) == list(trainer.checkpointer.record)
    assert (saved["config"]["term_height"], saved["config"]["term_tilt"]) == (0.3, 0.6)
    assert checkpoint_runtime(saved, "cpu").mdp == mdp

    restored, _ = make_trainer(tmp_path, mdp_cfg=mdp)
    restored.load_checkpoint(path)
    snapshot = restored.checkpointer.checkpoint(restored.iteration, restored.step_accumulator)
    assert_nested_equal(snapshot, saved)

    fresh, _ = make_trainer(tmp_path, mdp_cfg=mdp)
    rng = torch.get_rng_state(), random.getstate()
    fresh.checkpointer.load_weights(path)
    for name in ("policy", "wm", "critic"):
        assert_nested_equal(getattr(fresh.algorithm, name).state_dict(), saved[name])
    assert_nested_equal((torch.get_rng_state(), random.getstate()), rng)
