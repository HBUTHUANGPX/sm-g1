"""Exercise independently owned learning state and the runner's event boundaries."""
import pytest

from test_training_cycle_parity import make_trainer


def test_runner_calls_real_algorithm_in_training_order(tmp_path, monkeypatch):
    runner, _ = make_trainer(tmp_path)
    algorithm = runner.algorithm
    events = []
    for owner, names in ((algorithm, ("collect", "set_lr", "update_world_model", "update_actor_critic")),
                         (runner, ("log",))):
        for name in names:
            fn = getattr(owner, name)
            def traced(*args, _fn=fn, _name=name, **kwargs):
                events.append(_name)
                return _fn(*args, **kwargs)
            monkeypatch.setattr(owner, name, traced)
    runner.train()
    assert events == ["collect"] + ["set_lr", "collect", "update_world_model", "update_actor_critic", "log"] * 2
    assert algorithm.opt_policy.state and algorithm._obs_history is not None
    assert runner.iteration == 2 and algorithm.optimizer_steps > runner.iteration
    assert all(name not in vars(runner) for name in ("policy", "_pending", "_obs_history"))


@pytest.mark.parametrize("limit", [.25, 25.0])
def test_configured_action_limit_collection_imagination_and_restore(tmp_path, limit):
    import torch
    from mimic_baseline.tasks.supermimic.learning import ActorCfg

    actor = ActorCfg(hidden_dims=(64, 64), use_relative_orientation=False, action_limit=limit)
    runner, logs = make_trainer(tmp_path, actor=actor)
    algorithm = runner.algorithm
    with torch.no_grad():
        algorithm.policy.decoder[-1].bias.fill_(limit + 4)
    runner.train()
    assert algorithm.buffer.data["a"][:algorithm.buffer.size].abs().max().item() == limit
    assert all(row["Collection/action_clip_fraction"] == 1 for _, row in logs)
    assert all(row["Imagination/action_clip_fraction"] == 1 for _, row in logs)
    path = tmp_path / "actor.pt"
    runner.save_checkpoint(path)
    assert torch.load(path, weights_only=False)["learning"]["actor"] == {"action_limit": limit}
    restored, _ = make_trainer(tmp_path)
    restored.load_checkpoint(path)
    assert restored.algorithm.policy.action_limit == restored.algorithm.env.action_limit == limit
    fresh, _ = make_trainer(tmp_path)
    fresh.checkpointer.load_weights(path)
    assert fresh.algorithm.policy.action_limit == fresh.algorithm.env.action_limit == limit and fresh.algorithm.optimizer_steps == 0


def test_runner_evaluation_callback_reads_completed_checkpoint(tmp_path):
    import torch

    runner, _ = make_trainer(tmp_path)
    runner.cfg.log_dir = str(tmp_path / "checkpoints")
    runner.cfg.save_every = 2
    runner.cfg.eval_every = 1
    observed = []
    runner.evaluation_callback = lambda path: observed.append(
        (torch.load(path, weights_only=False)["iteration"], runner.iteration)
    )
    runner.train()
    assert observed == [(1, 1), (2, 2)]
    assert torch.load(tmp_path / "checkpoints" / "last.pt", weights_only=False)["iteration"] == 2
