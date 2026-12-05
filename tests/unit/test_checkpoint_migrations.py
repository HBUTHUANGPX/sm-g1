"""One checkpoint ingress owns archive migration; execution uses structured config."""

import inspect
from copy import deepcopy

import torch

from supermimic.learning.config import RunnerCfg
from supermimic.learning.utils.checkpoint import Checkpointer


def test_load_boundary_normalizes_without_mutation_or_rng_draws():
    raw = {"config": {"hist": 3, "wm_batch": 7, "extra": {"x": [1]}}, "iteration": 6600}
    original = deepcopy(raw)
    rng = torch.get_rng_state()
    loaded = Checkpointer.load(raw)
    assert isinstance(loaded.runner_cfg, RunnerCfg)
    assert loaded.runner_cfg.algorithm.hist == 3
    assert loaded.runner_cfg.algorithm.wm_batch_size == 7
    assert loaded.settings["newton_velocity_limits"] is False
    assert loaded.settings["actor_relative_orientation"] is False
    assert loaded["iteration"] == 6600 and raw == original
    torch.testing.assert_close(rng, torch.get_rng_state(), rtol=0, atol=0)
    assert Checkpointer.load(loaded) is loaded


def test_training_assembly_has_no_flat_config_dual_path():
    import importlib.util

    from supermimic.learning.networks.factory import build_models
    from supermimic.runtime.training import training_components

    assert importlib.util.find_spec("supermimic.learning.config.legacy") is None
    assert importlib.util.find_spec("supermimic.learning.trainer") is None
    assert not hasattr(RunnerCfg, "from_legacy_config")
    assert not hasattr(RunnerCfg, "to_legacy_dict")
    assert "legacy" not in inspect.signature(training_components).parameters
    assert "small_model" not in inspect.signature(build_models).parameters
