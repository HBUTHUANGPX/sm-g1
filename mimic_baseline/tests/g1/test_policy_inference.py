from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mimic_baseline.tasks.supermimic.contracts.layouts import TaskLayout
from mimic_baseline.tasks.supermimic.core.mdp import relative_root_orientation
from mimic_baseline.tasks.supermimic.evaluation import evaluate_tracking, policy_action
from mimic_baseline.tasks.supermimic.learning import Policy
from test_evaluation_profiles import FollowingEnv, make_motion


@pytest.mark.parametrize("with_orientation", [False, True])
def test_inference_matches_clean_forward_and_preserves_rng(with_orientation):
    layout = TaskLayout(29, tuple(range(29)), 14)
    policy = Policy(4, 3, hist=1, hidden=(8,), perception_dim=2, layout=layout,
                    actor_relative_orientation=with_orientation)
    history, goal, latent = torch.randn(2, 1, 4), torch.randn(2, 3), torch.randn(2, 2)
    actual, target = torch.eye(3).roll(1, 0), torch.eye(3)
    state = (None, actual.expand(2, 3, 3))
    reference = SimpleNamespace(now=SimpleNamespace(R=target.expand(2, 3, 3)))
    orientation = relative_root_orientation(state[1], reference.now.R) if with_orientation else None
    with torch.no_grad():
        policy.decoder[-1].bias[0] = 2.
    policy.action_limit = 0.75
    expected = policy(history, goal, latent, orientation).clamp(-0.75, 0.75)
    rng = torch.get_rng_state()
    action = policy.act_inference(history, goal, state=state, reference=reference, perception=latent)
    assert torch.equal(action, expected) and (action[:, 0] == 0.75).all()
    explicit = policy.act_inference(history, goal, perception=latent, relative_orientation=orientation)
    assert torch.equal(explicit, expected) and torch.equal(rng, torch.get_rng_state())
    if with_orientation:
        with pytest.raises(ValueError, match="state and reference"):
            policy.act_inference(history, goal, perception=latent)


@pytest.mark.parametrize("mocked", [False, True])
def test_public_raw_helper_preserves_value_and_gradient(mocked):
    value = torch.tensor([[21.]], requires_grad=True)
    def actor(history, goal):
        return value * 2

    policy = Mock(side_effect=actor) if mocked else actor
    raw = policy_action(policy, None, None, None, None)
    assert raw.item() == 42.
    raw.sum().backward()
    assert value.grad.item() == 2.
    if mocked:
        policy.assert_called_once_with(None, None)


def test_rollout_clips_bare_mock_policy(tmp_path):
    motion = make_motion(tmp_path)
    env = FollowingEnv(motion)
    step = Mock(wraps=env.step)
    env.step = step
    policy = Mock(return_value=torch.full((2, 29), 21.))
    evaluate_tracking(env, motion, None, policy, goal_frames=1, hist=1, use_original_lengths=True)
    assert (step.call_args_list[0].args[0] == 20.).all()
    assert policy.call_count == step.call_count


@pytest.mark.parametrize("invalid_while_active", [True, False])
def test_rollout_only_rejects_nonfinite_active_rows(tmp_path, invalid_while_active):
    motion = make_motion(tmp_path)
    env = FollowingEnv(motion)
    policy = Policy(93, 73, hist=1, hidden=(8,), layout=motion.layout)
    first_end = int(motion.original_clip_len[0]) - 1
    calls = []

    def forward(history, goal, perception, relative_orientation):
        action = torch.zeros(2, 29)
        if invalid_while_active or len(calls) >= first_end:
            action[0, 0] = float("inf")
        calls.append(True)
        return action

    policy.forward = forward
    policy.act_inference = Mock(wraps=policy.act_inference)
    def run():
        return evaluate_tracking(env, motion, None, policy, goal_frames=1, hist=1,
                                 use_original_lengths=True)
    if invalid_while_active:
        with pytest.raises(FloatingPointError, match="Nonfinite policy action"):
            run()
        assert len(calls) == 1
    else:
        assert all(row["completed"] for row in run())
        assert len(calls) == int(motion.original_clip_len.max()) - 1
    assert policy.act_inference.call_count == len(calls)
