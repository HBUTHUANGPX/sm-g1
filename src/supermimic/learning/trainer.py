"""Compatibility constructor for the original injected training entry point."""

from __future__ import annotations

from supermimic.learning.runners.model_based_runner import ModelBasedRunner


class Trainer(ModelBasedRunner):
    def __init__(
        self,
        env,
        buffer,
        motion,
        mdp,
        world_model,
        policy,
        critic,
        unflatten_state,
        normalize_xi,
        cfg,
        *,
        evaluation_callback=None,
        **options,
    ):
        from supermimic.runtime.training import training_components

        components = training_components(
            env,
            buffer,
            mdp,
            world_model,
            policy,
            critic,
            unflatten_state,
            normalize_xi,
            cfg,
            **options,
        )
        super().__init__(*components, evaluation_callback=evaluation_callback)
