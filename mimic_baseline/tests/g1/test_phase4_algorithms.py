"""Phase 4 contracts for explicit algorithm composition."""

from types import SimpleNamespace


def test_algorithm_exposes_separate_operation_owners():
    from mimic_baseline.tasks.supermimic.learning.algorithms import SuperMimicAlgorithm

    owner = SimpleNamespace()
    algorithm = SuperMimicAlgorithm(owner)
    assert algorithm._collection._owner is owner
    assert algorithm._world_model._owner is owner
    assert algorithm._actor_critic._owner is owner
    assert algorithm._checkpoint._owner is owner
    assert callable(algorithm.update_world_model)
    assert callable(algorithm.update_policy_and_critic)
    assert callable(algorithm.collect)
    assert callable(algorithm.checkpoint)


def test_runner_delegates_to_the_same_algorithm():
    from mimic_baseline.tasks.supermimic.learning.runners import ModelBasedRunner

    calls = []

    class Algorithm:
        def train(self, *, refill_replay):
            calls.append(refill_replay)

    ModelBasedRunner(Algorithm()).learn(refill_replay=False)
    assert calls == [False]
