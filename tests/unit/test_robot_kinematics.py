import pytest
import torch

from supermimic.contracts.robot import RobotSpec
from supermimic.math.kinematics import URDFKinematics
from supermimic.math.kinematics_execution import BoundedKinematics, LeanKinematics


def fixture(tmp_path):
    path = tmp_path / "tiny.urdf"
    links = ["root"] + [f"l{i}" for i in range(5)]
    text = '<robot name="tiny">' + "".join(f'<link name="{n}"/>' for n in links)
    for i in range(5):
        text += f'<joint name="j{i}" type="revolute"><parent link="{links[i]}"/><child link="{links[i + 1]}"/><origin xyz="0.1 0 0"/><axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>'
    path.write_text(text + "</robot>")
    spec = RobotSpec("tiny", tuple(f"j{i}" for i in (2, 0, 4, 1, 3)), ("j1", "j0"), "root", ("l4", "root", "l1"))
    return path, spec


def test_generic_fk_permuted_coordinates_and_gradients(tmp_path):
    path, spec = fixture(tmp_path)
    reference = URDFKinematics(path, "cpu", spec=spec)
    assert reference.action_indices == (3, 1)
    for cls in (LeanKinematics, BoundedKinematics):
        candidate = cls(path, "cpu", spec=spec)

        def run(kin):
            p = torch.zeros(2, 3, requires_grad=True)
            q = torch.arange(10.0).reshape(2, 5).mul(0.03).requires_grad_()
            state = (p, torch.eye(3).expand(2, 3, 3), p, p, q, q)
            out = kin.forward(*state)
            grad = torch.autograd.grad(sum(x.square().sum() for x in out), (p, q))
            return out, grad

        a, ga = run(reference)
        b, gb = run(candidate)
        for x, y in zip(a + ga, b + gb):
            torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)


def test_unsupported_joint_fails_before_execution(tmp_path):
    path, spec = fixture(tmp_path)
    path.write_text(path.read_text().replace("revolute", "prismatic", 1))
    with pytest.raises(ValueError, match="Unsupported"):
        URDFKinematics(path, "cpu", spec=spec)


def test_nonunit_axis_pose_velocity_consistency(tmp_path):
    path, spec = fixture(tmp_path)
    path.write_text(path.read_text().replace('xyz="0 0 1"', 'xyz="0 0 2"'))
    kin = URDFKinematics(path, "cpu", spec=spec)
    p = torch.zeros(1, 3)
    R = torch.eye(3)[None]
    q = torch.zeros(1, 5)
    qd = torch.ones(1, 5)
    out = kin.forward(p, R, p, p, q, qd)
    eps = 1e-3
    ahead = kin.forward(p, R, p, p, q + eps * qd, qd)
    behind = kin.forward(p, R, p, p, q - eps * qd, qd)
    torch.testing.assert_close(out[2], (ahead[0] - behind[0]) / (2 * eps), atol=1e-5, rtol=1e-4)


def test_zero_axis_rejected(tmp_path):
    path, spec = fixture(tmp_path)
    path.write_text(path.read_text().replace('xyz="0 0 1"', 'xyz="0 0 0"', 1))
    with pytest.raises(ValueError, match="axis"):
        URDFKinematics(path, "cpu", spec=spec)


def test_reversed_joint_limits_rejected(tmp_path):
    path, spec = fixture(tmp_path)
    path.write_text(path.read_text().replace('lower="-2" upper="2"', 'lower="2" upper="-2"', 1))
    with pytest.raises(ValueError, match="limits"):
        URDFKinematics(path, "cpu", spec=spec)


def test_continuous_joint_without_position_limits_has_finite_reward(tmp_path):
    from types import SimpleNamespace

    from supermimic.tasks.tracking.mdp import MDP

    path, spec = fixture(tmp_path)
    path.write_text(
        path.read_text()
        .replace('type="revolute"', 'type="continuous"', 1)
        .replace('<limit lower="-2" upper="2"/>', '<limit effort="10" velocity="5"/>', 1)
    )
    kin = URDFKinematics(path, "cpu", spec=spec)
    index = spec.joint_names.index("j0")
    assert torch.isneginf(kin.q_lo[index]) and torch.isposinf(kin.q_hi[index])
    mdp = MDP(kin, SimpleNamespace(kin=kin), torch.zeros(5))
    q = torch.zeros(1, 5, requires_grad=True)
    shifted = q + torch.nn.functional.one_hot(torch.tensor(index), 5) * 100.0
    penalty = (torch.relu(mdp.soft_lo - shifted) + torch.relu(shifted - mdp.soft_hi)).square().sum()
    assert torch.isfinite(penalty) and penalty == 0
    penalty.backward()
    assert torch.isfinite(q.grad).all()
    p = torch.zeros(1, 3)
    R = torch.eye(3)[None]
    result = kin.forward(p, R, p, p, shifted.detach(), torch.ones_like(q))
    assert all(torch.isfinite(x).all() for x in result)
