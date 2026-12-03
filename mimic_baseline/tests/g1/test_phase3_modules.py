"""Phase 3 contracts for rsl_rl-style network/module ownership."""

import importlib

import torch

from mimic_baseline.tasks.supermimic.contracts.layouts import TaskLayout


def test_canonical_modules_and_storage_packages_are_importable_without_simulator():
    for module in (
        "mimic_baseline.tasks.supermimic.learning.networks.mlp",
        "mimic_baseline.tasks.supermimic.learning.modules.policy",
        "mimic_baseline.tasks.supermimic.learning.modules.critic",
        "mimic_baseline.tasks.supermimic.learning.modules.world_model",
        "mimic_baseline.tasks.supermimic.learning.storage.replay_buffer",
    ):
        importlib.import_module(module)


def test_module_relocation_preserves_state_dict_and_forward():
    from mimic_baseline.tasks.supermimic.learning.models import Policy as LegacyPolicy
    from mimic_baseline.tasks.supermimic.learning.modules.policy import Policy

    layout = TaskLayout(5, (3, 0), 2)
    kwargs = dict(
        obs_dim=layout.obs_dim,
        goal_dim=layout.goal_dim,
        hist=2,
        hidden=(16,),
        layout=layout,
    )
    torch.manual_seed(21)
    legacy = LegacyPolicy(**kwargs)
    torch.manual_seed(21)
    current = Policy(**kwargs)
    assert list(legacy.state_dict()) == list(current.state_dict())
    for key, value in legacy.state_dict().items():
        torch.testing.assert_close(value, current.state_dict()[key], rtol=0, atol=0)
    obs = torch.randn(3, 2, layout.obs_dim)
    goal = torch.randn(3, layout.goal_dim)
    torch.testing.assert_close(legacy(obs, goal), current(obs, goal), rtol=0, atol=0)


def test_storage_reexports_one_replay_owner():
    from mimic_baseline.tasks.supermimic.learning.storage import ReplayBuffer as LegacyReplay
    from mimic_baseline.tasks.supermimic.learning.storage import ReplayBuffer

    assert ReplayBuffer is LegacyReplay
    buffer = ReplayBuffer(3, 2, "cpu", layout=TaskLayout(5, (3, 0), 2))
    assert buffer.data["s"].shape[-1] == 25
