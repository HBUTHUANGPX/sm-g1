"""Bounded performance audit. Outputs are benchmarks, never evaluation success."""

import argparse
import cProfile
import hashlib
import json
import os
import pstats
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

from supermimic.cli import train as training_cli
from supermimic.learning.utils.checkpoint import Checkpointer


class BenchmarkComplete(Exception):
    pass


def portable_function(filename, line, name):
    value = filename.replace("\\", "/")
    if "/tasks/supermimic/" in value:
        value = value.split("/tasks/supermimic/", 1)[1]
    elif "/site-packages/" in value:
        value = value.split("/site-packages/", 1)[1]
    else:
        value = Path(value).name
    return f"{value}:{line}:{name}"


def allocator_snapshot(cuda):
    """Read allocator/device counters without releasing or allocating tensors.

    Device free memory includes consumers outside PyTorch's allocator. Native
    allocator counters may be unavailable or not meaningful with other backends;
    retain the backend and missing values rather than inferring fragmentation.
    Retry/OOM counters are cumulative, so compare the two snapshots as deltas.
    """
    stats = cuda.memory_stats()
    free, total = cuda.mem_get_info()
    backend = getattr(cuda, "get_allocator_backend", None)
    known_settings = {
        "backend:native",
        "backend:cudaMallocAsync",
        "expandable_segments:True",
        "expandable_segments:False",
    }
    configuration = {}
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        value = os.environ.get(key)
        if value is not None:
            parts = [part.strip() for part in value.split(",")]
            configuration[key] = (
                value if all(part in known_settings for part in parts) else "<set: unrecognized settings omitted>"
            )
    return {
        "backend": backend() if backend is not None else None,
        "configuration": configuration,
        "bytes": {
            kind: {field: stats.get(f"{kind}_bytes.all.{field}") for field in ("current", "peak")}
            for kind in ("allocated", "active", "reserved", "inactive_split")
        },
        "allocation_retries": stats.get("num_alloc_retries"),
        "out_of_memory_events": stats.get("num_ooms"),
        "device_free_bytes": int(free),
        "device_total_bytes": int(total),
    }


def run_training_window(
    trainer, original_train, kwargs, *, warmup_iterations, timing, start, finish, synchronize, clock=time.perf_counter
):
    """Observe original iteration boundaries; retain refill/log/save behavior."""
    algorithm = trainer.algorithm
    original_collect = algorithm.collect
    original_set_lr = algorithm.set_lr
    previous = {name: algorithm.__dict__.get(name) for name in ("collect", "set_lr")}
    existed = {name: name in algorithm.__dict__ for name in previous}
    first_iteration = trainer.iteration
    boundary = None
    measured_start = None
    timing["iteration_seconds"] = []

    def refill(count, **kwargs):
        begin = clock()
        result = original_collect(count, **kwargs)
        synchronize()
        timing["refill_seconds"] = clock() - begin
        algorithm.collect = original_collect
        return result

    def set_lr(iteration):
        nonlocal boundary, measured_start
        if iteration >= first_iteration + warmup_iterations:
            if boundary is None:
                start()
                boundary = clock()
                measured_start = iteration
            else:
                synchronize()
                now = clock()
                timing["iteration_seconds"].append(now - boundary)
                boundary = now
        return original_set_lr(iteration)

    algorithm.collect = refill
    algorithm.set_lr = set_lr
    try:
        return original_train(trainer, **kwargs)
    finally:
        for name in previous:
            if existed[name]:
                setattr(algorithm, name, previous[name])
            else:
                delattr(algorithm, name)
        if boundary is not None:
            synchronize()
            timing["iteration_seconds"].append(clock() - boundary)
            timing["measured_training_iterations"] = trainer.iteration - measured_start
            finish()


@contextmanager
def training_health_checks(trainer, result):
    """Opt-in synchronized diagnostics; never use these timings as throughput.

    Observe existing outputs without extra random draws or changing updates.
    Restore instance hooks even when validation or the training loop raises.
    """
    import torch

    result.update(
        passed=False,
        history={"calls": 0, "rows": 0, "padded_pairs": 0},
        losses={},
        gradient_norms={},
        real_history_checks=0,
    )
    algorithm = trainer.algorithm
    owners = {
        "_initial_observation_history": algorithm,
        "_clip_gradient_norm": algorithm,
        "accumulate": trainer.logger,
        "collect": algorithm,
    }
    original = {name: getattr(owner, name) for name, owner in owners.items()}
    owned = {name: owner.__dict__[name] for name, owner in owners.items() if name in owner.__dict__}

    def record(table, name, value):
        value = torch.as_tensor(value).detach()
        if not torch.isfinite(value).all().item():
            raise FloatingPointError(f"Nonfinite training diagnostic: {name}")
        lo, hi = value.min().item(), value.max().item()
        row = table.setdefault(name, {"calls": 0, "min": lo, "max": hi})
        row.update(calls=row["calls"] + 1, min=min(row["min"], lo), max=max(row["max"], hi))

    def history_check(history):
        actual = original["_initial_observation_history"](history)
        if not torch.isfinite(actual).all().item():
            raise FloatingPointError("Nonfinite imagined observation history")
        duplicate = history["ep_step"][:, :-1] == history["ep_step"][:, 1:]
        torch.testing.assert_close(actual[:, :-1][duplicate], actual[:, 1:][duplicate], rtol=0, atol=0)
        row = result["history"]
        row["calls"] += 1
        row["rows"] += actual.shape[0]
        row["padded_pairs"] += int(duplicate.sum().item())
        row["shape"] = list(actual.shape)
        return actual

    def gradient_check(stage, modules):
        norm = original["_clip_gradient_norm"](stage, modules)
        record(result["gradient_norms"], stage, norm)
        return norm

    def metrics_check(metrics, **kwargs):
        for name, value in metrics.items():
            if "loss" in name.lower():
                record(result["losses"], name, value)
        return original["accumulate"](metrics, **kwargs)

    def collect_check(count, **kwargs):
        value = original["collect"](count, **kwargs)
        actual = algorithm._obs_history
        if actual is not None:
            if not torch.isfinite(actual).all().item():
                raise FloatingPointError("Nonfinite collected observation history")
            result["real_history_checks"] += 1
        return value

    algorithm.collect = collect_check
    algorithm._initial_observation_history = history_check
    algorithm._clip_gradient_norm = gradient_check
    trainer.logger.accumulate = metrics_check
    try:
        yield
        result["passed"] = True
    finally:
        for name, owner in owners.items():
            if name in owned:
                setattr(owner, name, owned[name])
            else:
                delattr(owner, name)


def audit(
    checkpoint,
    data_root,
    output,
    *,
    robot=None,
    motion_file=None,
    robot_urdf=None,
    robot_usd=None,
    target="training",
    iterations=5,
    steps=256,
    actuators="grouped",
    kinematics="reference",
    profile="full_clean",
    verify_state_cache=False,
    verify_training_health=False,
    warmup_iterations=0,
    cprofile=True,
    fk_chunk_size=4096,
):
    if target not in ("training", "evaluation") or not 1 <= iterations <= 10 or not 1 <= steps <= 2048:
        raise ValueError("Bounded audit requires 1..10 training iterations and 1..2048 evaluation steps")
    if not 0 <= warmup_iterations < iterations:
        raise ValueError("warmup iterations must satisfy 0 <= warmup < iterations")
    if target == "evaluation" and warmup_iterations:
        raise ValueError("Evaluation requires zero warmup iterations")
    if actuators != "grouped" or kinematics not in ("reference", "batched", "bounded", "lean"):
        raise ValueError("Unsupported actuator or kinematics execution")
    if not isinstance(fk_chunk_size, int) or isinstance(fk_chunk_size, bool) or fk_chunk_size < 1:
        raise ValueError("fk_chunk_size must be a positive integer")
    if verify_state_cache and target != "evaluation":
        raise ValueError("State-cache validation requires evaluation")
    if verify_training_health and target != "training":
        raise ValueError("Training health checks require training target")
    import torch

    from supermimic.cli.evaluation_job import source_identity
    from supermimic.runtime.paths import project_root

    source = source_identity(project_root())
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    saved = Checkpointer.load(checkpoint, map_location="cpu")
    robot = robot or saved["config"]["robot_name"]
    if saved.get("format") != "supermimic-" + robot.replace("_", "-") + "-v1":
        raise ValueError("Expected ManagerBased checkpoint")
    start_iteration = saved["iteration"]
    config = saved["config"]
    del saved
    from supermimic.core.kinematics_execution import RobotKinematics

    original_fk = RobotKinematics.forward
    from supermimic.envs.manager_based import SuperMimicRLEnv

    state_checks = 0
    from supermimic.envs.evaluation import TrackingEvaluationEnv

    original_state = TrackingEvaluationEnv.state
    if verify_state_cache:

        def checked_state(env):
            nonlocal state_checks
            actual = original_state(env)
            if env._stepping and env._post_state is not None:
                fresh = SuperMimicRLEnv.state(env)
                for a, b in zip(actual, fresh, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                state_checks += 1
            return actual

    profiler = cProfile.Profile() if cprofile else None
    timing = {}
    health = {"enabled": verify_training_health}
    old_argv = sys.argv

    def start():
        torch.cuda.synchronize()
        timing["pre_measurement_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        timing["pre_measurement_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        timing["allocator_before_measurement"] = allocator_snapshot(torch.cuda)
        torch.cuda.reset_peak_memory_stats()
        timing["start"] = time.perf_counter()
        if profiler is not None:
            profiler.enable()

    def finish():
        if profiler is not None:
            profiler.disable()
        torch.cuda.synchronize()
        timing["measured_seconds"] = time.perf_counter() - timing.pop("start")
        timing["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        timing["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        timing["allocator_after_measurement"] = allocator_snapshot(torch.cuda)
        for kind in ("allocated", "reserved"):
            timing[f"whole_audit_peak_{kind}_gib"] = max(
                timing[f"pre_measurement_peak_{kind}_gib"], timing[f"peak_{kind}_gib"]
            )

    command = [
        "supermimic train",
        "--robot",
        robot,
        "--mode",
        "train" if target == "training" else "evaluate",
        "--resume",
        str(checkpoint),
        "--data-root",
        str(Path(data_root).resolve()),
        "--log-dir",
        str(output / "run"),
    ]
    for name, value in (("motion-file", motion_file), ("robot-urdf", robot_urdf), ("robot-usd", robot_usd)):
        if value is not None:
            command += ["--" + name, str(value)]
    if target == "training":
        from supermimic.learning.runners.model_based_runner import ModelBasedRunner

        original_train = ModelBasedRunner.train

        def train(trainer, **kwargs):
            context = training_health_checks(trainer, health) if verify_training_health else nullcontext()
            with context:
                return run_training_window(
                    trainer,
                    original_train,
                    kwargs,
                    warmup_iterations=warmup_iterations,
                    timing=timing,
                    start=start,
                    finish=finish,
                    synchronize=torch.cuda.synchronize,
                )

        command += [
            "--iterations",
            str(start_iteration + iterations),
            "--training-execution",
            actuators,
            "--kinematics-execution",
            "reference" if kinematics == "batched" else kinematics,
            "--fk-chunk-size",
            str(fk_chunk_size),
        ]
    else:
        from supermimic import evaluation

        original_evaluate = evaluation.evaluate_tracking

        def evaluate(env, *args, **kwargs):
            original_step = env.step
            count = 0

            def step(action):
                nonlocal count
                if count >= steps:
                    raise BenchmarkComplete()
                count += 1
                return original_step(action)

            env.step = step
            start()
            try:
                return original_evaluate(env, *args, **kwargs)
            finally:
                finish()
                timing["measured_steps"] = count
                env.step = original_step

        command += [
            "--kinematics-execution",
            kinematics,
            "--fk-chunk-size",
            str(fk_chunk_size),
            "--evaluation-execution",
            actuators,
            "--evaluation-profile",
            profile,
        ]
    error = None
    try:
        # Install hooks only after all setup/imports have succeeded, inside the
        # restoration scope. Import failures must not leak patches to callers.
        sys.argv = command
        if target == "training" and kinematics == "batched":
            RobotKinematics.forward = RobotKinematics.forward_fast
        if target == "training":
            ModelBasedRunner.train = train
        else:
            evaluation.evaluate_tracking = evaluate
        if verify_state_cache:
            TrackingEvaluationEnv.state = checked_state
        try:
            training_cli.main(command[1:])
        except BenchmarkComplete:
            pass
    except BaseException as exc:
        error = repr(exc)
        raise
    finally:
        sys.argv = old_argv
        TrackingEvaluationEnv.state = original_state
        RobotKinematics.forward = original_fk
        if target == "training":
            ModelBasedRunner.train = original_train
        else:
            evaluation.evaluate_tracking = original_evaluate
        rows = []
        if profiler is not None:
            profiler.create_stats()
            if profiler.stats:
                profiler.dump_stats(str(output / "cpu.prof"))
                stats = pstats.Stats(profiler)
                rows = [
                    {
                        "function": portable_function(*key),
                        "calls": value[1],
                        "self_seconds": value[2],
                        "cumulative_seconds": value[3],
                    }
                    for key, value in stats.stats.items()
                ]
                rows.sort(key=lambda r: r["cumulative_seconds"], reverse=True)
        with checkpoint.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        result = {
            "benchmark_only": True,
            "cprofile_enabled": cprofile,
            "warmup_iterations": warmup_iterations,
            "fk_chunk_size": fk_chunk_size,
            "experimental_training_batched_patch": target == "training" and kinematics == "batched",
            "state_cache_verification": {"enabled": verify_state_cache, "checked_reads": state_checks},
            "training_health": health,
            "target": target,
            "source": source,
            "checkpoint_sha256": digest,
            "checkpoint_iteration": start_iteration,
            "actuators": actuators,
            "kinematics": kinematics,
            "profile": profile if target == "evaluation" else None,
            "training_iterations": iterations if target == "training" else None,
            "training_shape": {
                k: config.get(k)
                for k in (
                    "num_envs",
                    "wm_batch",
                    "wm_batches",
                    "policy_batch",
                    "horizon",
                    "buffer_steps",
                    "warmup_steps",
                    "log_every",
                )
            },
            "timing": timing,
            "error": error,
            "cpu_top": rows[:100],
        }
        (output / "profile.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "cpu_top"}), flush=True)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data-root", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--robot")
    for name in ("motion-file", "robot-urdf", "robot-usd"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--target", choices=["training", "evaluation"], default="training")
    p.add_argument("--iterations", type=int, default=5)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--warmup-iterations", type=int, default=0)
    p.add_argument("--fk-chunk-size", type=int, default=4096)
    p.add_argument("--cprofile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--actuators", choices=["grouped"], default="grouped")
    p.add_argument("--kinematics", choices=["reference", "batched", "bounded", "lean"], default="reference")
    p.add_argument("--verify-state-cache", action="store_true")
    p.add_argument("--verify-training-health", action="store_true")
    p.add_argument("--profile", choices=["strict", "full_clean"], default="full_clean")
    audit(**vars(p.parse_args(argv)))
