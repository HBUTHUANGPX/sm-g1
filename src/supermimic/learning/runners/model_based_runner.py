"""Coordinate collection, optimizer updates, diagnostics and checkpoint publication."""

from __future__ import annotations

import os
from pathlib import Path

from supermimic.learning.config import RunnerCfg


class ModelBasedRunner:
    def __init__(self, cfg: RunnerCfg, algorithm, logger, checkpointer, *, evaluation_callback=None, observers=()):
        self.cfg = cfg
        self.algorithm = algorithm
        self.logger = logger
        self.checkpointer = checkpointer
        self.evaluation_callback = evaluation_callback
        self.observers = tuple(observers)
        self.distributed = algorithm.distributed
        self.iteration = 0
        self.step_accumulator = 0.0

    def log(self, *, final=False):
        algorithm = self.algorithm
        self.logger.log(
            self.iteration,
            diagnostics_fn=algorithm.world_model_diagnostics,
            sampler=algorithm.sampler,
            replay=algorithm.buffer,
            num_bins=algorithm.motion.num_bins,
            training_metrics=algorithm.training_metrics(self.iteration, self.cfg.wm_only_iters),
            wm_batches=self.cfg.algorithm.wm_batches,
            final=final,
        )

    def save_checkpoint(self, path):
        self.checkpointer.save_checkpoint(path, self.iteration, self.step_accumulator)

    def load_checkpoint(self, path, *, restore_rng=True):
        snapshot = self.checkpointer.load_checkpoint(path, restore_rng=restore_rng)
        self.iteration = int(snapshot["iteration"])
        self.step_accumulator = float(snapshot["step_accumulator"])
        return snapshot

    def _notify(self, event, **payload):
        for observer in self.observers:
            observer(event, self, **payload)

    def _accumulate(self, metrics):
        self._notify("metrics", metrics=metrics)
        self.logger.accumulate(metrics)

    def train(self, *, refill_replay: bool = True) -> None:
        """Observe lifecycle boundaries without replacing algorithm methods."""
        completed = False
        try:
            self._train(refill_replay=refill_replay)
            completed = True
        finally:
            self._notify("train_end", completed=completed)

    def _train(self, *, refill_replay: bool) -> None:
        """Run from the current iteration, refilling replay after a resume."""
        if refill_replay:
            self._notify("refill_start")
            self.algorithm.collect(self.cfg.replay.warmup_steps, iteration=self.iteration)
            self._notify("collect", actual=getattr(self.algorithm, "_obs_history", None))
            self._notify("refill_end")
            self.logger.profiler.drain()
            self.logger.clear()
        self.logger.start_interval(self.iteration)
        for iteration in range(self.iteration, self.cfg.iterations):
            self._notify("iteration_start", iteration=iteration)
            train_ret = getattr(self.logger, "_last_train_reward", None)
            if train_ret is not None:
                self.algorithm.set_lr(iteration, train_return=train_ret)
            else:
                self.algorithm.set_lr(iteration)
            self.step_accumulator += 1.0 / self.cfg.algorithm.utd
            collect_steps = int(self.step_accumulator)
            self.step_accumulator -= collect_steps
            self.algorithm.collect(collect_steps, iteration=iteration)
            self._notify("collect", actual=getattr(self.algorithm, "_obs_history", None))
            for _ in range(self.cfg.algorithm.wm_batches):
                self._accumulate(self.algorithm.update_world_model())
            if iteration >= self.cfg.wm_only_iters:
                self._accumulate(self.algorithm.update_actor_critic())
            self.iteration = iteration + 1
            if self.iteration % self.cfg.log_every == 0 or self.iteration == self.cfg.iterations:
                self.log(final=True)
            saved_this_iteration = bool(self.cfg.log_dir) and (
                self.iteration % self.cfg.save_every == 0 or self.iteration == self.cfg.iterations
            )
            if saved_this_iteration:
                checkpoint = Path(self.cfg.log_dir) / f"model_{self.iteration}.pt"
                self.save_checkpoint(checkpoint)
                if self.distributed is None or self.distributed.is_main:
                    # One serialization, with an atomic latest-checkpoint alias.
                    latest = checkpoint.with_name("last.pt")
                    alias = latest.with_suffix(".link.tmp")
                    alias.unlink(missing_ok=True)
                    os.link(checkpoint, alias)
                    os.replace(alias, latest)
            if (
                self.evaluation_callback is not None
                and self.cfg.eval_every
                and (self.iteration % self.cfg.eval_every == 0)
            ):
                checkpoint = Path(self.cfg.log_dir) / f"model_{self.iteration}.pt"
                if not saved_this_iteration:
                    self.save_checkpoint(checkpoint)
                if self.distributed is None or self.distributed.is_main:
                    self.evaluation_callback(checkpoint)

            self._notify("iteration_end", iteration=self.iteration)

    def run_healthcheck(self, target_iterations: int) -> None:
        """Run at least ten outer iterations and report actor/critic coverage."""
        if target_iterations < 10:
            raise ValueError("healthcheck requires at least 10 training iterations")
        if target_iterations <= self.cfg.wm_only_iters:
            raise ValueError(
                f"healthcheck target {target_iterations} must exceed "
                f"wm_only_iters={self.cfg.wm_only_iters} to exercise policy/critic updates"
            )
        start = self.iteration
        self.train(refill_replay=True)
        completed = self.iteration - start
        if completed < 10:
            raise RuntimeError(f"healthcheck completed only {completed} of the required 10 iterations")
        policy_rounds = max(0, self.iteration - max(start, self.cfg.wm_only_iters))
        if self.distributed is None or self.distributed.is_main:
            print(
                f"healthcheck passed: {completed} outer iterations, "
                f"{policy_rounds} policy/critic update rounds, "
                f"{self.algorithm.global_transitions} real transitions, "
                f"{self.algorithm.optimizer_steps} optimizer steps",
                flush=True,
            )
