def test_registry_is_explicit_and_robot_specs_are_separate():
    import pytest

    from supermimic.robots.registry import get_robot

    g1 = get_robot("g1").specification()
    rx = get_robot("rx_p2").specification()
    assert len(g1.action_indices) == 29 and len(rx.action_indices) == 27
    assert rx.fixed_joint_positions == (("neck_yaw_joint", 0.0), ("neck_pitch_joint", 0.0))
    with pytest.raises(ValueError, match="Unknown robot"):
        get_robot("pelvis")
