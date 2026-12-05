import subprocess
import sys

import pytest

from supermimic.cli.profile import audit, portable_function


def test_profile_rejects_unbounded_training_before_creating_outputs(tmp_path):
    with pytest.raises(ValueError, match="Bounded"):
        audit(tmp_path / "missing", tmp_path, tmp_path / "output", iterations=3000)
    assert not (tmp_path / "output").exists()


def test_profile_function_paths_do_not_publish_machine_locations():
    assert (
        portable_function("/private/home/source/tasks/supermimic/learning/policy.py", 12, "update")
        == "learning/policy.py:12:update"
    )
    assert (
        portable_function("C:\\Users\\Private\\site-packages\\torch\\autograd.py", 1, "backward")
        == "torch/autograd.py:1:backward"
    )


def test_profile_cli_help_without_simulator():
    assert "Bounded" in subprocess.check_output(
        [sys.executable, "-m", "supermimic", "profile", "--help"],
        text=True,
    )


def test_state_cache_validation_is_evaluation_only(tmp_path):
    import pytest

    from supermimic.cli.profile import audit

    with pytest.raises(ValueError, match="requires evaluation"):
        audit(tmp_path / "missing.pt", tmp_path, tmp_path / "out", target="training", verify_state_cache=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("warmup", [-1, 5, 6])
def test_profile_rejects_invalid_measurement_window(tmp_path, warmup):
    with pytest.raises(ValueError, match="warmup"):
        audit(tmp_path / "missing", tmp_path, tmp_path / "output", iterations=5, warmup_iterations=warmup)
    assert not (tmp_path / "output").exists()


def test_training_window_observes_runner_without_replacing_methods():
    from types import SimpleNamespace

    from supermimic.cli.profile import TrainingWindow
    from supermimic.learning.runners.model_based_runner import ModelBasedRunner

    events, timing, now = [], {}, [0.0]

    class Algorithm:
        distributed = None

        def collect(self, count, **kwargs):
            events.append(("collect", count))
            now[0] += count

        def set_lr(self, iteration):
            events.append(("lr", iteration))

        def update_world_model(self):
            return {}

        def update_actor_critic(self):
            return {}

    class Runner(ModelBasedRunner):
        def log(self, **kwargs):
            now[0] += 7

    cfg = SimpleNamespace(
        replay=SimpleNamespace(warmup_steps=10),
        algorithm=SimpleNamespace(utd=0.5, wm_batches=1),
        wm_only_iters=0, iterations=103, log_every=1000, log_dir=None, eval_every=0,
    )
    logger = SimpleNamespace(
        profiler=SimpleNamespace(drain=lambda: None), clear=lambda: None,
        start_interval=lambda i: None, accumulate=lambda m: None,
    )
    observer = TrainingWindow(
        warmup_iterations=1, timing=timing,
        start=lambda: events.append(("start", runner.iteration)),
        finish=lambda: events.append(("finish", runner.iteration)),
        synchronize=lambda: None, clock=lambda: now[0],
    )
    runner = Runner(cfg, Algorithm(), logger, None, observers=(observer,))
    runner.iteration = 100
    runner.train()
    assert timing["refill_seconds"] == 10
    assert timing["iteration_seconds"] == [2, 9]
    assert timing["measured_training_iterations"] == 2
    assert ("start", 101) in events and ("finish", 103) in events
    assert [x for x in events if x[0] == "lr"] == [("lr",100),("lr",101),("lr",102)]
    assert "collect" not in vars(runner.algorithm) and "set_lr" not in vars(runner.algorithm)


def test_profile_observers_preserve_real_training_values_gradients_and_rng(tmp_path):
    import random

    import torch
    from test_learning_contracts import assert_nested_equal
    from test_training_cycle_parity import make_trainer

    from supermimic.cli.profile import TrainingHealth, TrainingWindow

    snapshots = []
    for enabled in (False, True):
        torch.manual_seed(177)
        random.seed(177)
        runner, records = make_trainer(tmp_path)
        health, timing = {}, {}
        if enabled:
            observer = TrainingHealth(health)
            runner.observers = (
                TrainingWindow(warmup_iterations=1, timing=timing, start=lambda: None,
                               finish=lambda: None, synchronize=lambda: None), observer,
            )
            runner.algorithm.diagnostic_observer = observer
        runner.train()
        snapshot = runner.checkpointer.checkpoint(runner.iteration,runner.step_accumulator)
        snapshots.append((snapshot,records,torch.get_rng_state(),random.getstate(),[
            p.grad for model in (runner.algorithm.wm,runner.algorithm.policy,runner.algorithm.critic)
            for p in model.parameters()
        ]))
        if enabled:
            assert health["passed"] and health["history"]["calls"] == 2
            assert health["gradient_norms"]["actor update"]["calls"] == 2
            assert health["real_history_checks"] == 3
            assert timing["measured_training_iterations"] == 1
    assert_nested_equal(*snapshots)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target": "evaluation", "warmup_iterations": 1},
        {"fk_chunk_size": 0},
        {"kinematics": "unknown"},
        {"actuators": "unknown"},
    ],
)
def test_profile_rejects_invalid_execution_before_creating_outputs(tmp_path, kwargs):
    with pytest.raises(ValueError):
        audit(tmp_path / "missing", tmp_path, tmp_path / "out", **kwargs)
    assert not (tmp_path / "out").exists()


def test_allocator_snapshot_records_backend_without_inferring_fragmentation(monkeypatch):
    from types import SimpleNamespace

    from supermimic.cli.profile import allocator_snapshot

    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "unreviewed:value")
    cuda = SimpleNamespace(
        memory_stats=lambda: {"allocated_bytes.all.current": 123, "num_ooms": 0},
        mem_get_info=lambda: (456, 789),
        get_allocator_backend=lambda: "cudaMallocAsync",
    )
    result = allocator_snapshot(cuda)
    assert result["bytes"]["allocated"]["current"] == 123
    assert result["bytes"]["inactive_split"]["current"] is None
    assert result["device_free_bytes"] == 456
    assert result["backend"] == "cudaMallocAsync"
    assert result["out_of_memory_events"] == 0
    assert result["configuration"]["PYTORCH_ALLOC_CONF"] == "backend:cudaMallocAsync"
    assert "unreviewed" not in result["configuration"]["PYTORCH_CUDA_ALLOC_CONF"]


@pytest.mark.parametrize("bad", ["padding", "observation", "loss", "gradient"])
def test_training_health_observer_rejects_invalid_values(bad):
    import torch

    from supermimic.cli.profile import TrainingHealth

    result = {}
    observer = TrainingHealth(result)
    with pytest.raises((AssertionError, FloatingPointError)):
        if bad in ("padding", "observation"):
            observer("imagined_history", None,
                history={"ep_step":torch.tensor([[0,0]])},
                actual=torch.tensor([[[1.0],[2.0 if bad == "padding" else float("inf")]]]))
        elif bad == "loss":
            observer("metrics",None,metrics={"Loss/actor":torch.tensor(float("nan"))})
        else:
            observer("gradient",None,stage="actor update",norm=torch.tensor(float("nan")))
    assert not result["passed"]


def test_bounded_evaluation_publishes_partial_counts_on_failure(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import torch

    import supermimic.evaluation as evaluation_pkg
    from supermimic.cli import train as train_cli
    from supermimic.cli.profile import EvaluationWindow
    from supermimic.contracts import execution as execution_contracts
    from supermimic.core.configuration import DEFAULT_MDP_CFG
    from supermimic.envs import control_contract
    from supermimic.evaluation import profiles as eval_profiles

    env = SimpleNamespace(ep_step=torch.tensor([0, 0]))
    managed = SimpleNamespace(verified_state_reads=0)
    policy = SimpleNamespace(action_limit=1.0, load_state_dict=lambda *a, **kw: None, eval=lambda: None)
    run = SimpleNamespace(
        contract_settings=lambda: SimpleNamespace(goal_frames=1, goal_mode="reference", hist=1),
        execution=SimpleNamespace(evaluation_profile="strict"),
    )
    args = SimpleNamespace(log_dir=tmp_path, resume=tmp_path / "ckpt.pt")

    def failing_rollout(*a, **kw):
        env.ep_step = torch.tensor([5, 7])
        managed.verified_state_reads = 12
        raise RuntimeError("boom after partial rollout")

    monkeypatch.setattr(execution_contracts, "validate_robot_contract", lambda *a, **kw: None)
    monkeypatch.setattr(control_contract, "control_signature", lambda *a, **kw: {})
    monkeypatch.setattr(eval_profiles, "runtime_profile", lambda *a, **kw: {})
    monkeypatch.setattr(evaluation_pkg, "evaluate_tracking", failing_rollout)

    window = EvaluationWindow(16, lambda: None, lambda: None, {})
    with pytest.raises(RuntimeError, match="boom after partial rollout"):
        train_cli.run_evaluate(
            args,
            run,
            managed,
            env,
            None,
            SimpleNamespace(layout=None, mdp_cfg=DEFAULT_MDP_CFG),
            policy,
            SimpleNamespace(spec=None),
            {"policy": {}, "config": {}},
            window=window,
        )
    assert window.measured_steps == 7
    assert window.checked_reads == 12
