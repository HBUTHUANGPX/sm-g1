"""Phase 3 contracts for rsl_rl-style network/module ownership."""

import importlib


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


def test_network_factory_applies_explicit_parameters_to_real_layers():
    from torch import nn
    from mimic_baseline.tasks.supermimic.learning.config import (
        ActorCfg, CriticCfg, TrainingConfig, WorldModelCfg,
    )
    from mimic_baseline.tasks.supermimic.learning.networks.factory import build_models
    from mimic_baseline.tasks.supermimic.learning.networks.mlp import MLP

    layout = TaskLayout(5, (3, 0), 2)
    world, policy, critic = build_models(
        TrainingConfig(device="cpu"), layout=layout, small_model=True,
        actor=ActorCfg(hidden_dims=(13,), z_dim=7, activation="tanh", layer_norm=True,
                       output_weight_scale=0, use_relative_orientation=False),
        critic=CriticCfg(hidden_dims=(11,), activation="relu", layer_norm=True),
        world_model=WorldModelCfg(hidden_dims=(9,), activation="elu", layer_norm=False,
                                  out_norm_eps=0.05, target_mode="increment"),
    )
    for net in (policy.encoder, policy.decoder, critic.net, world.net):
        assert isinstance(net, MLP)
    assert policy.encoder[0].out_features == 13 and policy.encoder[-1].out_features == 7
    assert isinstance(policy.decoder[1], nn.LayerNorm) and isinstance(policy.decoder[2], nn.Tanh)
    assert policy.decoder[-1].weight.count_nonzero() == policy.decoder[-1].bias.count_nonzero() == 0
    assert policy.relative_orientation_dim == 0
    assert critic.net[0].out_features == 11 and isinstance(critic.net[1], nn.LayerNorm)
    assert isinstance(critic.net[2], nn.ReLU)
    assert world.net[0].out_features == 9 and isinstance(world.net[1], nn.ELU)
    assert world.out_norm.eps == 0.05 and world.target_mode == "increment"


def test_storage_allocates_configured_ring_for_task_layout():
    from mimic_baseline.tasks.supermimic.learning.config import ReplayCfg
    from mimic_baseline.tasks.supermimic.learning.storage import ReplayBuffer

    buffer = ReplayBuffer(ReplayCfg(buffer_steps=7), 2, "cpu", layout=TaskLayout(5, (3, 0), 2))
    assert buffer.T == 7 and buffer.data["s"].shape == (7, 2, 25)
