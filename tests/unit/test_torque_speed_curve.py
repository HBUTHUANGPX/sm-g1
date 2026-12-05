import pytest

from supermimic.envs.actuators.torque_speed import TorqueSpeedCurve, build_conservative_torque_speed_lookup


def test_curve_owns_validation_anchor_and_original_conservative_fit():
    curve = TorqueSpeedCurve((1.0, 2.0, 3.0), (4.0, 3.0, 0.0))
    anchored = curve.anchored()
    assert anchored.speeds_rpm == (0.0, 1.0, 2.0, 3.0)
    assert anchored.torques_nm == (4.0, 4.0, 3.0, 0.0)
    lookup = build_conservative_torque_speed_lookup([curve], speed_step_rpm=1.0)
    assert lookup.torque_limits_nm == (4.0, 4.0, 3.0, 0.0)
    with pytest.raises(ValueError, match="increasing"):
        TorqueSpeedCurve((1.0, 1.0), (4.0, 3.0)).anchored()
