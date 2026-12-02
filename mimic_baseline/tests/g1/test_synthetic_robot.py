import pytest
from mimic_baseline.tasks.supermimic.robots.registry import get_robot
from mimic_baseline.tasks.supermimic.data.motion import MotionLib

def test_synthetic_native_inputs_use_real_urdf_and_normalized_motion(tmp_path):
    from mimic_baseline.tasks.supermimic.robots.synthetic import write_inputs
    paths, urdf, mjcf = write_inputs(tmp_path)
    preset=get_robot("synthetic")
    kin=preset.kinematics(urdf,"cpu")
    motion=MotionLib(paths,kin,"cpu")
    assert len(kin.joint_names)==5
    assert kin.spec.action_indices==(3,0,4,1)
    assert motion.original_clip_len.tolist()==[51,76]
    assert motion.q[:,2].unique().tolist()==pytest.approx([0.2])
    assert motion.qd[:,2].count_nonzero()==0
    assert set(kin.spec.fixed_joint_positions)=={("mast_joint",0.2)}
    assert mjcf.is_file()
