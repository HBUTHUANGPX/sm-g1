"""Historical RX-P2 morphology; no asset data."""

from supermimic.contracts.robot import RobotSpec

RXP2_JOINT_NAMES = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "r_shoulder_pitch_joint",
    "r_shoulder_roll_joint",
    "r_shoulder_yaw_joint",
    "r_elbow_joint",
    "r_wrist_roll_joint",
    "r_wrist_pitch_joint",
    "l_shoulder_pitch_joint",
    "l_shoulder_roll_joint",
    "l_shoulder_yaw_joint",
    "l_elbow_joint",
    "l_wrist_roll_joint",
    "l_wrist_pitch_joint",
    "r_hip_pitch_joint",
    "r_hip_roll_joint",
    "r_hip_yaw_joint",
    "r_knee_joint",
    "r_ankle_pitch_joint",
    "r_ankle_roll_joint",
    "l_hip_pitch_joint",
    "l_hip_roll_joint",
    "l_hip_yaw_joint",
    "l_knee_joint",
    "l_ankle_pitch_joint",
    "l_ankle_roll_joint",
    "neck_yaw_joint",
    "neck_pitch_joint",
)

RXP2_TRACKED_BODY_NAMES = (
    "base_link",
    "l_hip_roll_link",
    "l_knee_link",
    "l_ankle_roll_link",
    "r_hip_roll_link",
    "r_knee_link",
    "r_ankle_roll_link",
    "waist_pitch_link",
    "l_shoulder_roll_link",
    "l_elbow_link",
    "l_wrist_pitch_link",
    "r_shoulder_roll_link",
    "r_elbow_link",
    "r_wrist_pitch_link",
)


def robot_spec(neck_yaw=0.0, neck_pitch=0.0):
    return RobotSpec(
        "mondo_rx_p2",
        RXP2_JOINT_NAMES,
        RXP2_JOINT_NAMES[:27],
        "base_link",
        RXP2_TRACKED_BODY_NAMES,
        fixed_joint_positions=(("neck_yaw_joint", neck_yaw), ("neck_pitch_joint", neck_pitch)),
        recovery_anchor="waist_pitch_link",
        recovery_feet=("l_ankle_roll_link", "r_ankle_roll_link"),
        recovery_hands=("l_wrist_pitch_link", "r_wrist_pitch_link"),
        recovery_required_bodies=("neck_pitch_link",),
    )


def configured_spec(cfg=None):
    return robot_spec(getattr(cfg, "neck_yaw", 0.0), getattr(cfg, "neck_pitch", 0.0))
