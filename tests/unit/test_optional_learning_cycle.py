"""Optional learning seams with deterministic synthetic sensor data and transport."""

import random
import sys
from contextlib import nullcontext
from copy import deepcopy
from types import ModuleType

import pytest
import torch
from test_learning_contracts import PREFIX, assert_nested_equal, frozen_imports
from test_training_cycle_parity import make_trainer


class CameraFixture:
    """Return the newest image on every imagined step."""

    stereo_mode = "off"
    capture_steps = 1

    def seed(self, frames, lag):
        return frames[:, -1]

    def read(self, state):
        return state

    def advance(self, state, depth, step, **kwargs):
        return depth, depth


def sensor_factory(module, historical, cfg, mdp, env, arch):
    models = module("learning.models" if historical else "learning")
    sensors = module("learning.perception" if historical else "learning.modules.perception")
    replay = module("learning.replay" if historical else "learning.storage").ReplayBuffer
    cfg.perception = cfg.critic_perception = True
    cfg.perception_arch = arch
    cfg.perception_burn_in = 1
    cfg.iterations = 1
    recurrent = arch == "recurrent"
    layout = mdp.layout
    goal = cfg.goal_frames * layout.goal_width(cfg.goal_mode)
    if recurrent:
        kwargs = {} if historical else {"layout": layout}
        world = models.RecurrentWorldModel(hidden=(16,), **kwargs)
        actor = models.DepthPolicy(layout.obs_dim, goal, hist=cfg.hist, hidden=(16,), **kwargs)
        critic = models.HeightCritic(layout.critic_dim + goal)
        perception = sensors.RecurrentPerception()
    else:
        world = models.WorldModel(hidden=(16,), latent_dim=cfg.perception_latent_dim, layout=layout)
        actor = models.Policy(
            layout.obs_dim, goal, hist=cfg.hist, hidden=(16,), perception_dim=cfg.perception_latent_dim, layout=layout
        )
        critic = models.Critic(layout.critic_dim + goal + cfg.perception_latent_dim)
        perception = sensors.Perception()
    buffer = replay(32, 2, "cpu", perception=True, recurrent=recurrent, burn_in=1, layout=layout)
    image = torch.linspace(0.2, 1.2, 40 * 40).view(1, 40, 40).expand(2, -1, -1)
    scan = torch.linspace(-0.1, 0.2, cfg.height_scan_dim).view(1, -1).expand(2, -1)
    env.perception = lambda: {"depth": image}
    env.camera_transport = CameraFixture()
    step = env.step

    def sensor_step(action):
        transition = step(action)
        transition.update(
            depth=image,
            depth1=image + 0.03,
            scan=scan,
            scan1=scan + 0.02,
            hit=scan > -0.05,
            hit1=scan > -0.06,
            clean_depth=image + 0.2,
            clean_depth1=image + 0.3,
            camera_frame=image,
            camera_lag=torch.zeros(2, dtype=torch.int32),
        )
        return transition

    env.step = sensor_step
    return world, actor, critic, buffer, env, {"perception": perception}


@pytest.mark.parametrize("arch", ["latent", "recurrent"])
def test_optional_optimizer_cycle_matches_frozen_algorithm(tmp_path, arch, monkeypatch):
    results = []
    for historical in (True, False):
        with frozen_imports() if historical else nullcontext():
            torch.manual_seed(311)
            random.seed(311)
            # The historical constructor unconditionally imports its external
            # camera package even when the environment injects the transport.
            camera = ModuleType(PREFIX + "camera")
            camera.CameraTransport = CameraFixture
            with monkeypatch.context() as injected:
                if historical and arch == "recurrent":
                    injected.setitem(sys.modules, camera.__name__, camera)
                runner, logs = make_trainer(
                    tmp_path,
                    robot="rx_p2" if arch == "recurrent" else "synthetic",
                    historical=historical,
                    sensor_factory=sensor_factory,
                    sensor_arch=arch,
                )
                runner.train()
                algorithm = runner if historical else runner.algorithm
                modules = [algorithm.policy, algorithm.wm, algorithm.critic, algorithm.perception]
                opts = [algorithm.opt_policy, algorithm.opt_wm, algorithm.opt_critic]
                results.append(
                    deepcopy(
                        (
                            [m.state_dict() for m in modules],
                            [o.state_dict() for o in opts],
                            [p.grad for m in modules for p in m.parameters()],
                            logs,
                            torch.get_rng_state(),
                            torch.rand(8),
                            random.random(),
                        )
                    )
                )
    assert_nested_equal(*results)


def test_generated_reference_decision_is_released_on_failed_step():
    from types import SimpleNamespace

    from supermimic.learning.algorithms.supermimic_perception import PerceptionSuperMimicAlgorithm

    events = []
    algorithm = PerceptionSuperMimicAlgorithm.__new__(PerceptionSuperMimicAlgorithm)
    algorithm.policy = SimpleNamespace(relative_orientation_dim=0)
    algorithm.profiler = SimpleNamespace(record=lambda _: nullcontext())
    algorithm.pmg = SimpleNamespace(
        prepare=lambda *a: events.append("prepare"),
        decision_context=lambda: {},
        release_decision_context=lambda: events.append("release decision"),
    )
    algorithm._obs_history = torch.zeros(1, 1, 2)
    ids = torch.tensor([-1])
    algorithm.reference = SimpleNamespace(
        retain=lambda i: events.append(("retain", i.item())), release=lambda i: events.append(("release", i.item()))
    )

    def step(action):
        ids.fill_(42)
        raise RuntimeError("fixture step failed")

    algorithm.env = SimpleNamespace(step=step)
    with pytest.raises(RuntimeError, match="fixture step failed"):
        with algorithm._prepare_reference(None) as decision:
            algorithm._record_transition(None, ids, decision)
    assert events == ["prepare", ("retain", -1), ("release", -1), "release decision"]
