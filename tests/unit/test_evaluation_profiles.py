from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_kinematics import make_urdf

from supermimic.data.converters.lafan1 import convert_clip
from supermimic.data.motion import MotionLib
from supermimic.data.reference import StaticReference
from supermimic.evaluation.rollout import evaluate_tracking
from supermimic.robots.g1.kinematics import G1Kinematics
from supermimic.robots.registry import get_robot
from supermimic.tasks.tracking.mdp import flatten_state


def make_motion(tmp_path):
    paths = []
    for i, frames in enumerate((4, 7)):
        raw = np.zeros((frames, 36))
        raw[:, 6] = 1
        source = tmp_path / f"walk{i}.csv"
        path = source.with_suffix(".npz")
        np.savetxt(source, raw, delimiter=",")
        convert_clip(source, path, spec=get_robot("g1").specification())
        paths.append(path)
    return MotionLib(paths, G1Kinematics(make_urdf(tmp_path), "cpu"), "cpu")


class FollowingEnv:
    def __init__(self, motion, fail_at=None):
        self.motion = motion
        self.N = 2
        self.f = motion.clip_start.clone()
        self.ep_step = torch.zeros(2, dtype=torch.long)
        self.a_prev = torch.zeros(2, 29)
        self.xi = torch.zeros(2, 33)
        self.fail_at = fail_at
        self.resets = 0

    def reset(self, env_ids, frames):
        self.resets += 1
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0

    def state(self):
        return StaticReference(self.motion).sample(*StaticReference(self.motion).locate(self.f)).now.state

    def policy_observation(self):
        return torch.zeros(2, 93)

    def step(self, action):
        self.ep_step += 1
        self.f = torch.minimum(self.f + 1, self.motion.clip_end)
        term = torch.zeros(2, dtype=torch.bool) if self.fail_at is None else self.ep_step >= self.fail_at
        return {
            "s1": flatten_state(self.state()),
            "r": torch.full((2,), 0.01),
            "term": term,
            "terms": {"e_body_pos": torch.zeros(2), "e_body_ori": torch.zeros(2)},
        }


@pytest.mark.parametrize("no_termination", [False, True])
def test_each_clip_stops_at_original_unpadded_endpoint(tmp_path, no_termination):
    motion = make_motion(tmp_path)
    env = FollowingEnv(motion)
    assert torch.any(motion.clip_len > motion.original_clip_len)
    rows = evaluate_tracking(
        env,
        motion,
        None,
        lambda h, g: torch.zeros(2, 29),
        goal_frames=1,
        hist=1,
        use_original_lengths=True,
        no_termination=no_termination,
    )
    assert [r["steps"] for r in rows] == (motion.original_clip_len - 1).tolist()
    assert all(r["completed"] for r in rows)
    assert env.resets == 1


def test_strict_stops_on_failure_but_diagnostic_rollout_continues(tmp_path):
    motion = make_motion(tmp_path)

    def run(ignore):
        env = FollowingEnv(motion, fail_at=2)
        return evaluate_tracking(
            env,
            motion,
            None,
            lambda h, g: torch.zeros(2, 29),
            goal_frames=1,
            hist=1,
            use_original_lengths=True,
            no_termination=ignore,
        )

    strict = run(False)
    full = run(True)
    assert [r["steps"] for r in strict] == [2, 2] and not any(r["completed"] for r in strict)
    assert [r["steps"] for r in full] == (motion.original_clip_len - 1).tolist()
    assert all(r["covered_to_end"] and r["tracking_success"] is None for r in full)


def test_clean_profile_requires_evaluation_and_disables_delay_noise():
    from supermimic.evaluation.profiles import configure_evaluation

    actuator = SimpleNamespace(min_delay=0, max_delay=4)
    cfg = SimpleNamespace(
        scene=SimpleNamespace(robot=SimpleNamespace(actuators={"joints": actuator})),
        eval_mode=True,
        max_delay=4,
        min_delay=0,
        reset_noise=True,
        episode_length_s=10,
    )
    configure_evaluation(cfg, "full_clean", longest_clip_steps=1000)
    assert cfg.max_delay == cfg.min_delay == 0 and cfg.reset_noise is False
    assert actuator.max_delay == actuator.min_delay == 0
    assert cfg.episode_length_s > 20
    with pytest.raises(ValueError):
        configure_evaluation(SimpleNamespace(eval_mode=False), "full_clean", longest_clip_steps=1)


def test_clean_runtime_audit_rejects_realized_delay_or_termination(tmp_path):
    from supermimic.evaluation.profiles import runtime_profile

    delay = SimpleNamespace(time_lags=torch.zeros(2, dtype=torch.long))
    env = SimpleNamespace(
        mdp=SimpleNamespace(kin=G1Kinematics(make_urdf(tmp_path), "cpu")),
        cfg=SimpleNamespace(
            eval_mode=True,
            observations=SimpleNamespace(obs=SimpleNamespace(enable_corruption=False)),
            max_delay=0,
            episode_length_s=100,
            recovery_enabled=True,
        ),
        command_manager=SimpleNamespace(get_term=lambda _: SimpleNamespace(reset_noise=False)),
        randomization=SimpleNamespace(eval_mode=True),
        xi=torch.zeros(2, 33),
        recovery_role=torch.zeros(2, dtype=torch.bool),
        termination_manager=SimpleNamespace(active_terms=[]),
        scene={"robot": SimpleNamespace(actuators={"joints": SimpleNamespace(positions_delay_buffer=delay)})},
    )
    env.xi[:, 0] = 1
    assert runtime_profile(env, "full_clean")["action_delay_ticks"] == {"joints": [0]}
    env.cfg.kinematics_execution = "batched"
    with pytest.raises(RuntimeError, match="kinematics"):
        runtime_profile(env, "full_clean")
    env.mdp.kin.forward = env.mdp.kin.forward_fast
    assert runtime_profile(env, "full_clean")["kinematics_execution"] == "batched"
    delay.time_lags[0] = 1
    with pytest.raises(RuntimeError, match="delay"):
        runtime_profile(env, "full_clean")
    delay.time_lags.zero_()
    env.termination_manager.active_terms = ["time_out"]
    with pytest.raises(RuntimeError, match="termination"):
        runtime_profile(env, "full_clean")


@pytest.mark.parametrize("fault", ["done", "autoreset", "nan"])
def test_clean_rollout_detects_runtime_faults(tmp_path, fault):
    motion = make_motion(tmp_path)
    env = FollowingEnv(motion)
    env.evaluation_profile = "full_clean"
    original = env.step

    def step(action):
        result = original(action)
        result["done"] = torch.zeros(2, dtype=torch.bool)
        if fault == "done":
            result["done"][0] = True
        if fault == "autoreset":
            env.ep_step.zero_()
        if fault == "nan":
            result["s1"][0, 0] = float("nan")
        return result

    env.step = step
    with pytest.raises((RuntimeError, FloatingPointError)):
        evaluate_tracking(
            env,
            motion,
            None,
            lambda h, g: torch.zeros(2, 29),
            goal_frames=1,
            hist=1,
            use_original_lengths=True,
            no_termination=True,
        )


def test_clean_reports_do_not_label_coverage_as_tracking_completion(tmp_path):
    import json

    from supermimic.evaluation.reporting import (
        write_clean_results,
    )

    grouped = write_clean_results(
        tmp_path,
        [
            dict(
                name="walk",
                category="walk",
                completed=True,
                covered_to_end=True,
                tracking_success=None,
                normalized_return=0.1,
            )
        ],
    )
    assert grouped["walk"]["coverage_rate"] == 1 and grouped["walk"]["tracking_success"] is None
    assert "completion_rate" not in grouped["walk"]
    assert "completed" not in json.loads((tmp_path / "perclip.json").read_text())["clips"][0]
    assert "completed" not in (tmp_path / "perclip.csv").read_text()


def test_progress_does_not_change_rollout_results(tmp_path):
    import json

    from supermimic.evaluation.rollout import RolloutProgress

    motion = make_motion(tmp_path)

    def run(callback=None):
        return evaluate_tracking(
            FollowingEnv(motion),
            motion,
            None,
            lambda h, g: torch.zeros(2, 29),
            goal_frames=1,
            hist=1,
            use_original_lengths=True,
            progress_callback=callback,
        )

    baseline = run()
    observed = run(RolloutProgress(tmp_path))
    assert observed == baseline
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["phase"] == "rollout_complete" and progress["step"] == 10
    assert progress["active_clips"] == 0 and progress["evaluated_transitions"] == 15


def test_checkpoint_action_limit_reaches_executed_evaluation_action(tmp_path):
    from supermimic.learning.config.networks import checkpoint_action_limit

    motion = make_motion(tmp_path)
    env = FollowingEnv(motion)
    observed = []
    step = env.step

    def record(action):
        observed.append(action.detach().clone())
        return step(action)

    env.step = record

    def policy(history, goal):
        return torch.full((2, 29), 3.0)

    policy.action_limit = checkpoint_action_limit({"learning": {"actor": {"action_limit": 0.75}}})
    evaluate_tracking(env, motion, None, policy, goal_frames=1, hist=1, use_original_lengths=True)
    assert observed and torch.all(observed[0] == 0.75)
    assert max(a.max().item() for a in observed) == 0.75


def test_bounded_diagnostic_rollout_uses_original_loop_without_success_claim(tmp_path):
    motion = make_motion(tmp_path)
    env = FollowingEnv(motion)
    rows = evaluate_tracking(
        env,motion,None,lambda h,g:torch.zeros(2,29),goal_frames=1,hist=1,
        use_original_lengths=True,no_termination=True,max_steps=2,
    )
    assert [r["steps"] for r in rows] == [2,2]
    assert not any(r["completed"] or r["covered_to_end"] for r in rows)
    assert env.resets == 1
