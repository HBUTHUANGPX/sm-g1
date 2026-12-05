import subprocess
import sys
from pathlib import Path

import pytest

from supermimic.cli.profile_runtime import audit, portable_function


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
    root = Path(__file__).resolve().parents[2]
    assert "Bounded" in subprocess.check_output(
        [sys.executable, str(root / "scripts/profile_g1_runtime.py"), "--help"],
        text=True,
    )


def test_state_cache_validation_is_evaluation_only(tmp_path):
    import pytest

    from supermimic.cli.profile_runtime import audit

    with pytest.raises(ValueError, match="requires evaluation"):
        audit(tmp_path / "missing.pt", tmp_path, tmp_path / "out", target="training", verify_state_cache=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("warmup", [-1, 5, 6])
def test_profile_rejects_invalid_measurement_window(tmp_path, warmup):
    with pytest.raises(ValueError, match="warmup"):
        audit(tmp_path / "missing", tmp_path, tmp_path / "output", iterations=5, warmup_iterations=warmup)
    assert not (tmp_path / "output").exists()


def test_training_window_keeps_original_calls_and_measures_final_save():
    from supermimic.cli import profile_runtime as module

    assert hasattr(module, "run_training_window"), "Training window hook is missing"
    events = []
    now = [0.0]

    class Algorithm:
        def collect(self, count):
            events.append(("collect", count))
            now[0] += count

        def set_lr(self, iteration):
            events.append(("lr", iteration))

    class Trainer:
        iteration = 100
        algorithm = Algorithm()

        def train(self):
            self.algorithm.collect(10)
            for i in range(100, 103):
                self.algorithm.set_lr(i)
                self.algorithm.collect(2)
                self.iteration = i + 1
            now[0] += 7  # Original final checkpoint serialization belongs to last iteration.

    trainer = Trainer()
    timing = {}
    module.run_training_window(
        trainer,
        Trainer.train,
        {},
        warmup_iterations=1,
        timing=timing,
        start=lambda: events.append(("start", trainer.iteration)),
        finish=lambda: events.append(("finish", trainer.iteration)),
        synchronize=lambda: None,
        clock=lambda: now[0],
    )
    assert timing["refill_seconds"] == 10
    assert timing["iteration_seconds"] == [2, 9]
    assert timing["measured_training_iterations"] == 2
    assert ("start", 101) in events
    assert ("finish", 103) in events
    assert [x for x in events if x[0] == "lr"] == [("lr", 100), ("lr", 101), ("lr", 102)]
    assert "set_lr" not in trainer.algorithm.__dict__
    assert "collect" not in trainer.algorithm.__dict__


def test_training_window_restores_instance_overrides_after_failure():
    from types import SimpleNamespace

    from supermimic.cli.profile_runtime import run_training_window

    def collect(count):
        return None

    def set_lr(iteration):
        return None

    trainer = SimpleNamespace(iteration=8, algorithm=SimpleNamespace(collect=collect, set_lr=set_lr))
    finished = []
    timing = {}

    def train(instance):
        instance.algorithm.collect(4)
        instance.algorithm.set_lr(8)
        raise RuntimeError("training failure")

    with pytest.raises(RuntimeError, match="training failure"):
        run_training_window(
            trainer,
            train,
            {},
            warmup_iterations=0,
            timing=timing,
            start=lambda: None,
            finish=lambda: finished.append(True),
            synchronize=lambda: None,
            clock=lambda: 0,
        )
    assert trainer.algorithm.collect is collect
    assert trainer.algorithm.set_lr is set_lr
    assert finished == [True]
    assert timing["measured_training_iterations"] == 0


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

    from supermimic.cli.profile_runtime import allocator_snapshot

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


def test_training_health_checks_observe_and_restore():
    from types import SimpleNamespace

    import torch

    from supermimic.cli.profile_runtime import training_health_checks

    class Algorithm:
        _obs_history = None

        def collect(self, count):
            self._obs_history = torch.ones(2, 3, 1)

        def _initial_observation_history(self, history):
            return history["observations"]

        @staticmethod
        def _clip_gradient_norm(stage, modules):
            return torch.tensor(2.0)

    class Logger:
        def accumulate(self, metrics, **kwargs):
            return "unchanged"

    trainer, result = SimpleNamespace(algorithm=Algorithm(), logger=Logger()), {}
    with training_health_checks(trainer, result):
        history = dict(
            ep_step=torch.tensor([[0, 0, 1], [4, 5, 6]]),
            observations=torch.tensor([[[1.0], [1.0], [2.0]], [[3.0], [4.0], [5.0]]]),
        )
        trainer.algorithm.collect(1)
        assert trainer.algorithm._initial_observation_history(history) is history["observations"]
        assert trainer.algorithm._clip_gradient_norm("actor update", None) == 2
        assert trainer.logger.accumulate({"Model/loss": torch.tensor(3.0)}) == "unchanged"
    assert set(trainer.algorithm.__dict__) == {"_obs_history"}
    assert vars(trainer.logger) == {}
    assert result["real_history_checks"] == 1
    assert result["passed"] and result["history"]["padded_pairs"] == 1
    assert result["gradient_norms"]["actor update"]["max"] == 2
    assert result["losses"]["Model/loss"]["min"] == 3


@pytest.mark.parametrize("bad", ["padding", "observation", "loss", "gradient"])
def test_training_health_checks_reject_invalid_values_and_restore(bad):
    from types import SimpleNamespace

    import torch

    from supermimic.cli.profile_runtime import training_health_checks

    algorithm = SimpleNamespace(
        _initial_observation_history=lambda h: h["observations"],
        _clip_gradient_norm=lambda *a: torch.tensor(float("nan")),
        collect=lambda count: None,
    )
    logger = SimpleNamespace(accumulate=lambda *a, **k: None)
    trainer = SimpleNamespace(algorithm=algorithm, logger=logger)
    originals = dict(algorithm.__dict__), dict(logger.__dict__)
    result = {}
    with pytest.raises((AssertionError, FloatingPointError)):
        with training_health_checks(trainer, result):
            if bad in ("padding", "observation"):
                trainer.algorithm._initial_observation_history(
                    dict(
                        ep_step=torch.tensor([[0, 0]]),
                        observations=torch.tensor([[[1.0], [2.0 if bad == "padding" else float("inf")]]]),
                    )
                )
            elif bad == "loss":
                trainer.logger.accumulate({"Loss/actor": torch.tensor(float("nan"))})
            else:
                trainer.algorithm._clip_gradient_norm("actor update", None)
    assert (vars(algorithm), vars(logger)) == originals
    assert not result["passed"]
