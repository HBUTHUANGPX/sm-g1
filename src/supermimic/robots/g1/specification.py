"""Unitree G1 ordered morphology and humanoid recovery roles."""

from supermimic.contracts.robot import RobotSpec

G1_JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
G1_TRACKED_BODY_NAMES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)


def robot_spec():
    return RobotSpec(
        "unitree_g1",
        G1_JOINT_NAMES,
        G1_JOINT_NAMES,
        "pelvis",
        G1_TRACKED_BODY_NAMES,
        recovery_anchor="torso_link",
        recovery_feet=("left_ankle_roll_link", "right_ankle_roll_link"),
        recovery_hands=("left_wrist_yaw_link", "right_wrist_yaw_link"),
        recovery_required_bodies=("pelvis_contour_link", "torso_link"),
    )


def configured_spec(cfg=None):
    return robot_spec()


def validation_options():
    """G1 native recovery acceptance, independent of other robot presets."""
    return {"require_self_contacts": True, "expected_armature": 0.03}
