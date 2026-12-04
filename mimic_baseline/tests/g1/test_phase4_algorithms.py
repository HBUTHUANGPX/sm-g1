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


def test_direct_algorithm_roundtrip_keeps_execution_limit(tmp_path):
    from mimic_baseline.tasks.supermimic.learning import ActorCfg
    runner, _ = make_trainer(tmp_path, actor=ActorCfg(hidden_dims=(64, 64),
                             use_relative_orientation=False, action_limit=.25))
    alg = runner.algorithm
    alg.load_state_dict(alg.state_dict())
    assert alg.policy.action_limit == alg.env.action_limit == .25


@pytest.mark.parametrize("weights_only", [True, False])
def test_rejected_late_critic_preserves_entire_learner(tmp_path, weights_only):
    from copy import deepcopy
    import torch
    from test_learning_contracts import assert_nested_equal
    from mimic_baseline.tasks.supermimic.learning import ActorCfg

    runner, _ = make_trainer(tmp_path, actor=ActorCfg(hidden_dims=(64, 64),
                             use_relative_orientation=False, action_limit=.25))
    runner.train()
    owner = runner.algorithm
    original = deepcopy(runner.checkpointer.checkpoint(runner.iteration, runner.step_accumulator))
    broken = deepcopy(original)
    broken["learning"]["actor"]["action_limit"] = .5
    broken["policy"]["decoder.0.weight"].add_(10.)
    broken["wm"]["net.0.weight"].add_(1.)
    del broken["critic"][next(reversed(broken["critic"]))]
    path = tmp_path / "rejected.pt"
    torch.save(broken, path)
    load = runner.checkpointer.load_weights if weights_only else runner.load_checkpoint
    with pytest.raises((RuntimeError, ValueError), match="critic|key"):
        load(path)
    assert owner.env.action_limit == owner.policy.action_limit == .25
    assert_nested_equal(original, runner.checkpointer.checkpoint(runner.iteration, runner.step_accumulator))


@pytest.mark.parametrize("malformed", ["optimizer", "sampler", "environment", "rng", "counter"])
def test_full_restore_preflights_every_destination(tmp_path, malformed):
    from copy import deepcopy
    import torch
    from mimic_baseline.tasks.supermimic.data.sampling import MasterySampler
    from test_learning_contracts import assert_nested_equal

    runner, _ = make_trainer(tmp_path)
    runner.train()
    checkpointer = runner.checkpointer
    sampler = MasterySampler(runner.algorithm.motion, 2, "cpu")
    checkpointer.sampler = sampler
    sampler._active.fill_(True)
    env_stat = torch.zeros(3)
    checkpointer.environment_stats = lambda: {"bin_G": env_stat}
    checkpointer.restore_environment_stats = lambda stats: env_stat.copy_(stats["bin_G"])
    original = deepcopy(checkpointer.checkpoint(runner.iteration, runner.step_accumulator))
    changed = deepcopy(original)
    changed["policy"]["decoder.0.weight"].add_(2)
    changed["sampler"]["mastery"].add_(.1)
    changed["environment_stats"]["bin_G"].fill_(1)
    if malformed == "optimizer":
        row = next(iter(changed["opt_critic"]["state"].values()))
        row["exp_avg"] = torch.zeros(2, 3, 4)
    elif malformed == "sampler":
        changed["sampler"]["max_ratio"] = torch.zeros(2, 3)
    elif malformed == "environment":
        changed["environment_stats"]["bin_G"] = torch.zeros(7)
    elif malformed == "rng":
        changed["rng"]["torch"] = torch.zeros(3, dtype=torch.uint8)
    else:
        changed["optimizer_steps"] = -1
    path = tmp_path / "invalid.pt"
    torch.save(changed, path)
    with pytest.raises((ValueError, RuntimeError)):
        runner.load_checkpoint(path)
    assert sampler._active.all()
    assert_nested_equal(original, checkpointer.checkpoint(runner.iteration, runner.step_accumulator))
