"""Native solver tests: limits must affect THIS step's position integration."""

import importlib
import importlib.util

import newton
import numpy as np
import pytest
import warp as wp

MODULE = "supermimic.envs.physics.newton_velocity"


def adapter():
    assert importlib.util.find_spec(MODULE) is not None, "shared pre-integration limiter is missing"
    return importlib.import_module(MODULE).VelocityLimitedMuJoCo


def model(count=5, worlds=2):
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    for i in range(count):
        body = b.add_link(mass=1.0, inertia=wp.mat33(np.eye(3)), label=f"body_{i}")
        j = b.add_joint_revolute(
            -1, body, velocity_limit=float(i + 1), limit_lower=-1e6, limit_upper=1e6, label=f"joint_{count - i}"
        )
        b.add_articulation([j])
    out = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    out.replicate(b, world_count=worlds)
    return out.finalize(device="cuda:0")


@pytest.mark.parametrize("count", [5, 31])
def test_limits_apply_before_position_integration_and_read_live_limits(count):
    cls = adapter()
    m = model(count)
    solver = cls(m, integrator="implicitfast", use_mujoco_contacts=True)
    s, o = m.state(), m.state()
    s.joint_qd.assign(np.full(m.joint_dof_count, 200.0, dtype=np.float32))
    newton.eval_fk(m, s.joint_q, s.joint_qd, s)
    before = s.joint_q.numpy()
    solver.step(s, o, m.control(), None, 0.005)
    expected = np.tile(np.arange(1, count + 1), 2)
    np.testing.assert_allclose(o.joint_qd.numpy(), expected, atol=1e-5)
    np.testing.assert_allclose(o.joint_q.numpy() - before, expected * 0.005, atol=1e-5)
    # A reset/model update can change limits; captured mapping must not freeze values.
    m.joint_velocity_limit.fill_(0.5)
    solver.step(o, s, m.control(), None, 0.005)
    np.testing.assert_allclose(s.joint_qd.numpy(), 0.5, atol=1e-5)


def test_inactive_limits_are_bitwise_equivalent_to_upstream():
    cls = adapter()
    m = model()
    native = newton.solvers.SolverMuJoCo(m, integrator="implicitfast")
    limited = cls(m, integrator="implicitfast")
    a, b, c, d = (m.state() for _ in range(4))
    initial = np.linspace(-0.2, 0.2, m.joint_dof_count, dtype=np.float32)
    for s in (a, c):
        s.joint_qd.assign(initial)
        newton.eval_fk(m, s.joint_q, s.joint_qd, s)
    for _ in range(5):
        native.step(a, b, m.control(), None, 0.005)
        limited.step(c, d, m.control(), None, 0.005)
        a, b, c, d = b, a, d, c
    np.testing.assert_array_equal(a.joint_q.numpy(), c.joint_q.numpy())
    np.testing.assert_array_equal(a.joint_qd.numpy(), c.joint_qd.numpy())
    np.testing.assert_array_equal(native.mjw_data.qacc_warmstart.numpy(), limited.mjw_data.qacc_warmstart.numpy())


def test_unsupported_integrator_is_rejected():
    with pytest.raises(ValueError, match="integrator"):
        adapter()(model(), integrator="rk4")


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_invalid_velocity_limit_is_rejected(value):
    m = model()
    m.joint_velocity_limit.fill_(value)
    with pytest.raises(ValueError, match="velocity"):
        adapter()(m)


@pytest.mark.parametrize("integrator", ["euler", "implicitfast", "implicit"])
def test_root_norm_limits_nonfinite_visibility_and_graph_capture(integrator):
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    b.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    m = b.finalize(device="cuda:0")
    solver = adapter()(m, integrator=integrator, root_velocity_limits={0: (2.0, 3.0)})
    s, o = m.state(), m.state()
    s.joint_qd.assign(np.array([30.0, 40.0, 0.0, 0.0, 0.0, 100.0], dtype=np.float32))
    newton.eval_fk(m, s.joint_q, s.joint_qd, s)
    solver.step(s, o, m.control(), None, 0.005)
    np.testing.assert_allclose(np.linalg.norm(o.joint_qd.numpy()[:3]), 2.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(o.joint_qd.numpy()[3:]), 3.0, atol=1e-5)
    np.testing.assert_allclose(o.joint_q.numpy()[:3], [0.006, 0.008, 0.0], atol=1e-5)
    with wp.ScopedCapture() as capture:
        solver.step(s, o, m.control(), None, 0.005)
    wp.capture_launch(capture.graph)
    assert np.isfinite(o.joint_q.numpy()).all()
    # The limiter must not convert a solver failure into apparently healthy state.
    invalid = solver.mjw_data.qvel.numpy()
    invalid[0, 0] = np.nan
    invalid[0, 4] = np.inf
    solver.mjw_data.qvel.assign(invalid)
    solver._limit_velocity(solver.mjw_model, solver.mjw_data)
    result = solver.mjw_data.qvel.numpy()
    assert np.isnan(result[0, 0]) and np.isinf(result[0, 4])


def test_asset_selected_rk4_is_rejected_after_resolution():
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    newton.solvers.SolverMuJoCo.register_custom_attributes(b)
    b.add_body(mass=1.0, inertia=wp.mat33(np.eye(3)))
    m = b.finalize(device="cuda:0")
    m.mujoco.integrator.fill_(1)
    with pytest.raises(ValueError, match="resolved.*integrator"):
        adapter()(m)
