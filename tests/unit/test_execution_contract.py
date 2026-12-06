import copy
from dataclasses import replace

import pytest

from supermimic.contracts.execution import robot_contract, validate_robot_contract
from supermimic.contracts.layouts import TaskLayout
from supermimic.robots.registry import get_robot
from tests.helpers.checkpoint_fixtures import HistoricalConfig as TrainingConfig


def fixture():
    spec = get_robot("synthetic").specification()
    layout = TaskLayout(5, spec.action_indices, len(spec.tracked_body_names))
    cfg = TrainingConfig(robot_name="synthetic", actuator_type="delayed_pd")
    control = {"default_q": [0.0, 0.0, 0.2, 0.0, 0.0], "action_scale": [0.0625] * 4}
    return spec, layout, cfg, control


@pytest.mark.parametrize(
    "field,value",
    [
        ("goal_mode", "state_relative"),
        ("hist", 3),
        ("max_delay", 2),
        ("actuator_type", "implicit"),
        ("recovery_enabled", True),
    ],
)
def test_checkpoint_rejects_semantic_change_even_when_dimensions_match(field, value):
    spec, layout, cfg, control = fixture()
    ck = {"robot_contract": robot_contract(spec, layout, config=cfg, control=control)}
    with pytest.raises(ValueError, match="contract"):
        validate_robot_contract(ck, spec, layout, config=replace(cfg, **{field: value}), control=control)


def test_checkpoint_control_mapping_rejects_but_provenance_changes_do_not():
    spec, layout, cfg, control = fixture()
    ck = {
        "robot_contract": robot_contract(spec, layout, config=cfg, control=control),
        "provenance": {"code": "older", "data_sha256": "older"},
    }
    validate_robot_contract(ck, spec, layout, config=cfg, control=control)
    ck["provenance"] = {"code": "newer", "data_sha256": "newer"}
    validate_robot_contract(ck, spec, layout, config=cfg, control=control)
    other = copy.deepcopy(control)
    other["action_scale"][0] *= 2
    with pytest.raises(ValueError, match="contract"):
        validate_robot_contract(ck, spec, layout, config=cfg, control=other)


def test_full_restore_restores_saved_python_rng(tmp_path, monkeypatch):
    import random
    from types import SimpleNamespace

    import torch

    from supermimic.learning.algorithms import SuperMimicAlgorithm
    from supermimic.learning.utils.checkpoint import Checkpointer
    from tests.helpers.checkpoint_fixtures import build_fixture_models as build_models
    from tests.helpers.checkpoint_fixtures import runner_from_config

    spec, layout, cfg, control = fixture()
    cfg.device = "cpu"
    cfg.newton_velocity_limits = False  # This fixture represents a pre-execution-contract checkpoint.
    wm, policy, critic = build_models(cfg, layout=layout, small_model=True)
    opts = [torch.optim.Adam(m.parameters()) for m in (wm, policy, critic)]
    saved = {
        "format": "supermimic-synthetic-v1",
        "provenance": {"small_model": True},
        "config": cfg.as_dict(),
        "robot_contract": robot_contract(spec, layout),
        "wm": wm.state_dict(),
        "policy": policy.state_dict(),
        "critic": critic.state_dict(),
        "opt_wm": opts[0].state_dict(),
        "opt_policy": opts[1].state_dict(),
        "opt_critic": opts[2].state_dict(),
        "iteration": 2,
        "sim_steps": 8,
        "transitions": 8,
        "windows": 2,
        "optimizer_steps": 6,
        "step_accumulator": 0.0,
    }
    initial = random.getstate()
    try:
        random.seed(21)
        saved["rng"] = {"python": random.getstate(), "torch": torch.get_rng_state()}
        expected = random.random()
        path = tmp_path / "saved.pt"
        torch.save(saved, path)
        random.seed(42)
        monkeypatch.setattr("supermimic.envs.inspection.control_contract.control_signature", lambda env: {})
        algorithm = SuperMimicAlgorithm.__new__(SuperMimicAlgorithm)
        from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG

        algorithm.mdp = SimpleNamespace(mdp_cfg=DEFAULT_MDP_CFG)
        algorithm.device = torch.device("cpu")
        algorithm.wm, algorithm.policy, algorithm.critic = wm, policy, critic
        algorithm.opt_wm, algorithm.opt_policy, algorithm.opt_critic = opts
        algorithm.distributed = algorithm.sampler = None
        algorithm.cuda_cache = SimpleNamespace(reset_clock=lambda: None)
        checkpointer = Checkpointer(
            algorithm,
            cfg.as_dict(),
            {},
            lambda: {},
            lambda ck, **kw: validate_robot_contract(ck, spec, layout, config=cfg, control={}, **kw),
            lambda: {},
            lambda state: None,
            runner_cfg=runner_from_config(cfg, small_model=True),
        )
        restored = checkpointer.load_checkpoint(path)
        assert random.random() == expected
        assert restored["iteration"] == 2 and algorithm.optimizer_steps == 6
    finally:
        random.setstate(initial)
