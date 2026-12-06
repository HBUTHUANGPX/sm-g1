"""Replay samples, endpoint masks, caches and RNG compared to frozen revision."""

from types import SimpleNamespace

import pytest
import torch
from test_learning_contracts import assert_nested_equal, baseline_module, frozen_imports

from supermimic.learning.storage import ReplayBuffer


def test_replay_helpers_have_explicit_storage_inputs():
    import supermimic.learning.storage as replay

    assert hasattr(replay, "__path__"), "replay ownership package missing"
    import inspect

    from supermimic.learning.storage import indexing, sampling

    for fn in (indexing.rows_for_ages, indexing.gather, sampling.weighted_logical, sampling.mixed_logical):
        assert "self" not in inspect.signature(fn).parameters


class Owners:
    def __init__(self):
        self.calls = []

    def retain(self, x):
        self.calls.append(("retain", x.clone()))

    def release(self, x):
        self.calls.append(("release", x.clone()))


def populated(cls, recurrent=False, mixed=False, joints=5):
    from supermimic.contracts.layouts import TaskLayout

    owner = Owners()
    layout = TaskLayout(29, tuple(range(29)), 14) if joints == 29 else TaskLayout(5, (4, 0), 2)
    b = cls(
        13,
        3,
        "cpu",
        layout=layout,
        perception=recurrent,
        recurrent=recurrent,
        burn_in=2,
        camera_capacity=2,
        reference=owner if mixed else None,
        pmg_fraction=0.4 if mixed else 0.0,
    )
    if mixed and joints == 29:
        assert b.data["policy_obs"].shape == (13, 3, 93)
    for step in range(20):
        row = {k: torch.zeros_like(v[0]) for k, v in b.data.items()}
        row["s"].fill_(step)
        row["s1"].fill_(step + 1)
        row["f"][:] = torch.tensor([(step + i) % 20 for i in range(3)])
        row["ep_step"][:] = torch.tensor([(step + i) % 7 for i in range(3)])
        row["done"][:] = row["ep_step"] == 6
        if mixed:
            row["ref_id"][:] = torch.tensor([0, -1, -2])
            row["policy_obs"][:, : layout.obs_dim] = step + torch.arange(layout.obs_dim)
            row["ref_phase"].fill_(step)
            row["pmg_decision"][:] = torch.tensor([False, True, True])
            row["generated_source"][:] = row["ref_id"] < 0
        b.add(row)
    return b, owner


def assert_replay_sample_equal(expected, actual, joints, mixed):
    # The frozen optional synthetic schema allocated 66 columns for 18 features.
    # Compare every feature and verify its discarded padding before exact comparison.
    if joints == 5 and mixed:
        for fields in expected if isinstance(expected, tuple) else (expected,):
            if "policy_obs" in fields:
                obs = fields["policy_obs"]
                assert obs.shape[-1] == 66 and obs[..., 18:].count_nonzero() == 0
                fields["policy_obs"] = obs[..., :18]
    assert_nested_equal(expected, actual)


@pytest.mark.parametrize("hist", [1, 2, 10])
@pytest.mark.parametrize(
    "recurrent,mixed,joints",
    [
        (False, False, 5),
        (True, False, 5),
        (False, True, 5),
        (True, True, 5),
        (False, True, 29),
        (True, True, 29),
    ],
)
def test_replay_wrap_reset_terminal_rng_and_cache_parity(hist, recurrent, mixed, joints):
    old = baseline_module("learning/replay.py").ReplayBuffer
    with frozen_imports():
        a, oa = populated(old, recurrent, mixed, joints)
    b, ob = populated(ReplayBuffer, recurrent, mixed, joints)
    motion = SimpleNamespace(
        frame_bin=torch.arange(20) // 5, num_bins=4, clip_id=torch.arange(20) // 10, clip_end=torch.tensor([9, 19])
    )
    probability = torch.tensor([0.1, 0.2, 0.3, 0.4])
    for weights in (None, probability, probability):
        for method, args in [("sample_windows", (12, 3)), ("sample_starts", (12, hist, 1, motion))]:
            kw = dict(bin_probabilities=weights)
            if method == "sample_windows":
                kw["motion"] = motion
            ga = torch.Generator().manual_seed(97)
            gb = torch.Generator().manual_seed(97)
            with frozen_imports():
                torch.manual_seed(12)
                x = getattr(a, method)(*args, generator=ga, **kw)
                ra = torch.get_rng_state()
            torch.manual_seed(12)
            y = getattr(b, method)(*args, generator=gb, **kw)
            assert_replay_sample_equal(x, y, joints, mixed)
            assert torch.equal(ga.get_state(), gb.get_state()) and torch.equal(ra, torch.get_rng_state())
            assert_nested_equal(a.sampling_metrics, b.sampling_metrics)
        if weights is not None:
            assert list(a._sampling_cache) == list(b._sampling_cache)
            for key in a._sampling_cache:
                # Cache identity keys intentionally reference each owner's tensors.
                assert_nested_equal(a._sampling_cache[key][1], b._sampling_cache[key][1])
                assert_nested_equal(a._sampling_cache[key][3], b._sampling_cache[key][3])
    if mixed:
        ga = torch.Generator().manual_seed(51)
        gb = torch.Generator().manual_seed(51)
        with frozen_imports():
            expected = a.sample_starts(8, hist, 1, motion, ga, decision_only=True)
        assert_replay_sample_equal(expected, b.sample_starts(8, hist, 1, motion, gb, decision_only=True), joints, mixed)
    pointers = {k: v.data_ptr() for k, v in b.data.items()}
    a.clear()
    b.clear()
    assert not b._sampling_cache and b.size == 0
    assert pointers == {k: v.data_ptr() for k, v in b.data.items()}
    assert_nested_equal(oa.calls, ob.calls)
    a.close()
    b.close()


def test_replay_helpers_share_storage():
    from supermimic.learning.storage import indexing

    b, _ = populated(ReplayBuffer)
    rows = torch.tensor([0])
    envs = torch.tensor([0])
    actual = indexing.gather(("s",), rows, envs, data=b.data)
    assert torch.equal(actual["s"], b.data["s"][rows, envs])
    b.data["s"][0, 0].fill_(123)
    assert indexing.gather(("s",), rows, envs, data=b.data)["s"].eq(123).all()


def test_mixed_replay_accepts_observation_from_five_joint_mdp():
    from supermimic.contracts.layouts import TaskLayout
    from supermimic.tasks.tracking.mdp import MDP

    layout = TaskLayout(5, (4, 0, 2), 2)
    joints = torch.arange(5, dtype=torch.float32)
    kin = SimpleNamespace(layout=layout, q_lo=joints - 10, q_hi=joints + 10)
    mdp = MDP(kin, SimpleNamespace(kin=kin), torch.zeros_like(joints))
    p = torch.zeros(1, 3)
    q = joints.unsqueeze(0)
    state = (p, torch.eye(3).unsqueeze(0), p, p, q, q)
    observation = mdp.obs(state, torch.ones(1, 3), torch.zeros(1, layout.xi_dim))
    replay = ReplayBuffer(2, 1, "cpu", layout=layout, reference=Owners(), pmg_fraction=0.4)
    assert observation.shape == (1, 19)
    transition = {name: torch.zeros_like(field[0]) for name, field in replay.data.items()}
    transition["policy_obs"] = observation
    replay.add(transition)
    assert replay.size == 1
    assert torch.equal(replay.data["policy_obs"][0], observation)
