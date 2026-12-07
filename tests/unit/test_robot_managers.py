import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch

from supermimic.contracts.layouts import TaskLayout


def test_nonprefix_action_partial_reset_and_simulator_binding(monkeypatch):
    class ActionTerm:
        def __init__(self, cfg, env):
            self.cfg, self._env, self.num_envs, self.device = cfg, env, 2, "cpu"

    stub = ModuleType("isaaclab.managers.action_manager")
    stub.ActionTerm = ActionTerm
    monkeypatch.setitem(sys.modules, "isaaclab.managers.action_manager", stub)
    path = Path(__file__).parents[2] / "src/supermimic/envs/mdp/actions.py"
    spec = importlib.util.spec_from_file_location("_generic_action_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    layout = TaskLayout(5, (3, 0), 2)
    command = SimpleNamespace(default_q=torch.arange(5.0), joint_ids=torch.tensor([4, 2, 0, 1, 3]), layout=layout)
    writes = {}
    robot = SimpleNamespace(set_joint_position_target_index=lambda **kw: writes.update(kw))
    env = SimpleNamespace(
        scene={"robot": robot},
        command_manager=SimpleNamespace(get_term=lambda _: command),
        xi=torch.full((2, 9), 0.1),
        action_scale=torch.tensor([2.0, 3.0]),
    )
    term = module.ResidualJointPositionAction(SimpleNamespace(asset_name="robot", action_dim=2), env)
    term.process_actions(torch.ones(2, 2))
    torch.testing.assert_close(term._targets, torch.tensor([[3.1, 1, 2, 5.1, 4.0]]).expand(2, -1))
    torch.testing.assert_close(term.processed_actions, torch.tensor([[5.1, 3.1]]).expand(2, -1))
    term.apply_actions()
    assert torch.equal(writes["joint_ids"], command.joint_ids)
    term.reset(torch.tensor([0]))
    assert term.raw_actions[0].sum() == 0 and term.raw_actions[1].sum() == 2
    torch.testing.assert_close(term._targets[0], torch.tensor([0.1, 1, 2, 3.1, 4.0]))


def _make_randomizer(monkeypatch, layout, **kwargs):
    from supermimic.envs.physics import randomization

    warp = ModuleType("warp")
    warp.to_torch = lambda value: value
    monkeypatch.setitem(sys.modules, "warp", warp)
    newton = ModuleType("newton")
    newton.ModelFlags = SimpleNamespace(SHAPE_PROPERTIES=1)
    monkeypatch.setitem(sys.modules, "newton", newton)
    ground_mu = torch.ones(3)
    model = SimpleNamespace(shape_body=torch.tensor([-1, 0, -1]), shape_material_mu=ground_mu)
    manager = SimpleNamespace(get_model=lambda: model, add_model_change=lambda flag: None)
    robot = SimpleNamespace(
        root_view=SimpleNamespace(get_attribute=lambda *args: torch.ones(3, 1, 2)),
        data=SimpleNamespace(body_com_pose_b=SimpleNamespace(torch=torch.zeros(3, 1, 7))),
        set_coms_index=lambda **kwargs: None,
    )
    obj = randomization.EpisodeRandomization(
        robot, torch.zeros(3, layout.xi_dim), 0, physics_manager=manager, layout=layout, **kwargs
    )
    return obj, ground_mu


def test_randomization_uses_layout_and_preserves_draw_order(monkeypatch):
    for n in (5, 29):
        layout = TaskLayout(n, tuple(range(n)), 2)
        obj, _ = _make_randomizer(monkeypatch, layout)
        ids = torch.tensor([0, 2])
        torch.manual_seed(123)
        obj.resample(ids)
        next_draw = torch.rand(1)
        torch.manual_seed(123)
        expected = torch.zeros(2, n + 4)
        expected[:, 0] = torch.empty(2).uniform_(0.3, 1.2)
        expected[:, 1 : 1 + n] = torch.empty(2, n).uniform_(-0.01, 0.01)
        offsets = torch.empty(2, 3).uniform_()
        offsets[:, 0].mul_(0.05).add_(-0.025)
        offsets[:, 1:].mul_(0.1).add_(-0.05)
        expected[:, 1 + n :] = offsets
        assert torch.equal(next_draw, torch.rand(1))
        assert torch.equal(obj.xi[ids], expected)
        assert obj.xi[1].count_nonzero() == 0
        expected[:, 0] = (expected[:, 0] - 0.75) / 0.45
        expected[:, 1 : 1 + n] /= 0.01
        expected[:, 1 + n :] /= 0.05
        assert torch.equal(obj.ranges.normalize(obj.xi[ids], layout), expected)


def test_custom_randomization_ranges_and_ground_friction(monkeypatch):
    from supermimic.tasks.tracking.configuration import DomainRandRangesCfg

    layout = TaskLayout(5, tuple(range(5)), 2)
    ranges = DomainRandRangesCfg(
        friction=(1.4, 2.0),
        calibration_scale=0.3,
        com_ranges=((0.1, 0.2), (-0.4, -0.3), (0.6, 0.9)),
    )
    obj, ground_mu = _make_randomizer(monkeypatch, layout, ranges=ranges)
    assert torch.equal(ground_mu, torch.tensor([1.4, 1.0, 1.4]))
    ids = torch.tensor([2, 0])
    torch.manual_seed(47)
    obj.resample(ids)
    torch.manual_seed(47)
    friction = torch.empty(2).uniform_(1.4, 2.0)
    calibration = torch.empty(2, 5).uniform_(-0.3, 0.3)
    offsets = torch.rand(2, 3)
    for axis, (lo, hi) in enumerate(ranges.com_ranges):
        offsets[:, axis].mul_(hi - lo).add_(lo)
    assert torch.equal(obj.xi[ids], torch.cat((friction[:, None], calibration, offsets), dim=1))
    assert torch.equal(ranges.normalize(obj.xi[ids], layout)[:, layout.com], offsets / 0.05)
    assert obj.xi[1].count_nonzero() == 0


def test_evaluation_keeps_legacy_ground_and_fixed_robot_friction(monkeypatch):
    from supermimic.tasks.tracking.configuration import DomainRandRangesCfg

    layout = TaskLayout(5, tuple(range(5)), 2)
    ids = torch.tensor([2, 0])
    rng_state = torch.get_rng_state()
    obj, ground_mu = _make_randomizer(
        monkeypatch, layout, eval_mode=True, ranges=DomainRandRangesCfg(friction=(1.4, 2.0))
    )
    obj._newton_mu.fill_(0.7)
    obj.xi.fill_(-2.0)
    obj.resample(ids)
    assert torch.equal(torch.get_rng_state(), rng_state)
    assert torch.equal(ground_mu, torch.tensor([0.3, 1.0, 0.3]))
    assert torch.all(obj._newton_mu[ids] == 1.0)
    assert torch.all(obj._newton_mu[1] == 0.7)
    assert torch.all(obj.xi[ids, 0] == 1.0)
    assert torch.all(obj.xi[ids, 1:] == 0.0)
    assert torch.all(obj.xi[1] == -2.0)


def test_manager_constructs_randomizer_with_mdp_ranges():
    import ast

    from supermimic.envs.physics import randomization

    path = Path(randomization.__file__).parents[1] / "core/manager_based.py"
    tree = ast.parse(path.read_text())
    manager = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SuperMimicRLEnv")
    loader = next(n for n in manager.body if isinstance(n, ast.FunctionDef) and n.name == "load_managers")
    (call,) = (n for n in ast.walk(loader) if isinstance(n, ast.Call) and ast.unparse(n.func) == "EpisodeRandomization")
    (ranges,) = (kw.value for kw in call.keywords if kw.arg == "ranges")
    assert ast.unparse(ranges) == "self.mdp.domain_rand_cfg"




def test_injected_mdp_rejects_same_width_different_joint_or_goal_order():
    from dataclasses import replace

    import pytest

    from supermimic.contracts.robot import RobotSpec
    from supermimic.runtime import preparation as configuration

    spec = RobotSpec("tiny", ("a", "b"), ("a", "b"), "root", ("root",))
    layout = TaskLayout(2, (0, 1), 1)
    motion = SimpleNamespace(kin=SimpleNamespace(spec=spec), layout=layout)
    mdp = SimpleNamespace(kin=SimpleNamespace(spec=spec), layout=layout)
    configuration.validate_mdp_contract(mdp, motion)
    for changed in (
        SimpleNamespace(kin=SimpleNamespace(spec=replace(spec, joint_names=("b", "a"))), layout=layout),
        SimpleNamespace(kin=SimpleNamespace(spec=spec), layout=TaskLayout(2, (0, 1), 1, (1, 0))),
    ):
        with pytest.raises(ValueError, match="contract"):
            configuration.validate_mdp_contract(changed, motion)


def test_scene_ground_uses_training_floor_and_preserves_evaluation_material():
    """Instantiate the actual scene declaration with CPU stand-ins for Kit schemas."""
    import ast
    from copy import deepcopy

    from supermimic.envs.physics import randomization
    from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG, DomainRandRangesCfg, EvalPhysicsDefaultsCfg

    envs = Path(randomization.__file__).parents[1]
    source = envs / "configs/base.py"
    tree = ast.parse(source.read_text())
    scene = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SuperMimicSceneCfg")
    schemas = SimpleNamespace(
        **{
            name: (lambda **kw: SimpleNamespace(**({"usd_path": "ground.usd", **kw}))) if name == "GroundPlaneCfg" else SimpleNamespace
            for name in (
                "GroundPlaneCfg",
                "PhysxRigidBodyMaterialCfg",
                "DistantLightCfg",
                "DomeLightCfg",
            )
        }
    )
    namespace = dict(
        configclass=lambda cls: cls,
        InteractiveSceneCfg=object,
        AssetBaseCfg=SimpleNamespace,
        sim_utils=schemas,
        ENV_SPACING=2.5,
        DEFAULT_MDP_CFG=DEFAULT_MDP_CFG,
    )
    exec(compile(ast.Module(body=[scene], type_ignores=[]), str(source), "exec"), namespace)

    for bounds, evaluation, evaluation_floor, expected in (
        ((0.3, 1.2), False, 0.7, 0.3),
        ((0.0, 1.1), False, 0.7, 0.0),
        ((1.4, 2.0), False, 0.7, 1.4),
        ((0.0, 1.1), True, 0.3, 0.3),
        ((1.4, 2.0), True, 0.3, 0.3),
        ((1.4, 2.0), True, 0.7, 0.7),
    ):
        cfg = namespace["SuperMimicSceneCfg"]()
        cfg.ground = deepcopy(cfg.ground)
        cfg.bind_ground_friction(DomainRandRangesCfg(friction=bounds, evaluation=EvalPhysicsDefaultsCfg(ground_friction=evaluation_floor)), eval_mode=evaluation)
        material = cfg.ground.spawn.physics_material
        assert material.static_friction == material.dynamic_friction == expected
        assert material.friction_combine_mode == "max" and material.restitution == 0.0


def test_startup_physics_and_reset_calibration_separation(monkeypatch):
    from supermimic.envs.physics import randomization

    warp = ModuleType("warp")
    warp.to_torch = lambda value: value
    monkeypatch.setitem(sys.modules, "warp", warp)
    newton = ModuleType("newton")
    newton.ModelFlags = SimpleNamespace(SHAPE_PROPERTIES=1)
    monkeypatch.setitem(sys.modules, "newton", newton)
    model = SimpleNamespace(shape_body=torch.tensor([-1, 0, -1]), shape_material_mu=torch.ones(3))
    model_changes = []
    com_writes = []
    manager = SimpleNamespace(get_model=lambda: model, add_model_change=lambda flag: model_changes.append(flag))
    robot = SimpleNamespace(
        root_view=SimpleNamespace(get_attribute=lambda *args: torch.ones(3, 1, 2)),
        data=SimpleNamespace(body_com_pose_b=SimpleNamespace(torch=torch.zeros(3, 1, 7))),
        set_coms_index=lambda **kwargs: com_writes.append(kwargs["env_ids"]),
    )
    layout = TaskLayout(5, tuple(range(5)), 2)
    obj = randomization.EpisodeRandomization(robot, torch.zeros(3, layout.xi_dim), 0, physics_manager=manager, layout=layout)

    # Startup physics randomization with env_ids=None updates all envs once.
    obj.resample_physics(None)
    assert len(model_changes) == 1
    assert len(com_writes) == 1
    assert com_writes[0].tolist() == [0, 1, 2]
    assert (obj.xi[:, 0] > 0).all()
    assert obj.xi[:, layout.calibration].count_nonzero() == 0

    # Reset calibration updates xi calibration only and never mutates Newton/PhysX.
    physics_before = (obj.xi[:, 0].clone(), obj.xi[:, layout.com].clone())
    obj.resample_calibration(torch.tensor([0, 2]))
    assert len(model_changes) == 1
    assert len(com_writes) == 1
    assert torch.equal(obj.xi[:, 0], physics_before[0])
    assert torch.equal(obj.xi[:, layout.com], physics_before[1])
    assert obj.xi[torch.tensor([0, 2]), layout.calibration].count_nonzero() > 0
    assert obj.xi[1, layout.calibration].count_nonzero() == 0
