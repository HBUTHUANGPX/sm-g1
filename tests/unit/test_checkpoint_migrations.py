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


def test_cpu_metadata_read_preserves_empty_device_rng():
    from supermimic.learning.utils.restore import check_rng

    raw = {"config": {}, "rng": {"torch": torch.get_rng_state(), "cuda": []}}
    loaded = Checkpointer.load(raw)
    check_rng(loaded, torch.device("cpu"))
    assert raw["rng"]["cuda"] == []


def test_cpu_ingress_defers_device_rng_selection():
    from supermimic.learning.utils.restore import cuda_rng_state

    states = [torch.tensor([11], dtype=torch.uint8), torch.tensor([22], dtype=torch.uint8)]
    loaded = Checkpointer.load({"config": {}, "rng": {"cuda": states}})
    reused = Checkpointer.load(loaded, map_location="cuda:1")
    assert reused is loaded
    assert torch.equal(cuda_rng_state(reused["rng"], torch.device("cuda:1")), states[1])
    assert torch.equal(cuda_rng_state(reused["rng"], torch.device("cuda:0")), states[0])


def test_unavailable_device_rng_is_rejected_only_at_restore():
    import pytest

    from supermimic.learning.utils.restore import cuda_rng_state

    loaded = Checkpointer.load({"config": {}, "rng_by_rank": [{"cuda": []}]})
    with pytest.raises(ValueError, match="CUDA RNG"):
        cuda_rng_state(loaded["rng_by_rank"][0], torch.device("cuda:1"))
