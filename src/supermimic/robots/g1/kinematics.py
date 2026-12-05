"""G1 presets of the shared URDF forward-kinematics implementations."""

from supermimic.core.kinematics_execution import (
    BatchedKinematics,
    BoundedKinematics,
    LeanKinematics,
    RobotKinematics,
)
from supermimic.robots.g1.specification import G1_JOINT_NAMES as G1_JOINT_NAMES
from supermimic.robots.g1.specification import G1_TRACKED_BODY_NAMES as G1_TRACKED_BODY_NAMES
from supermimic.robots.g1.specification import robot_spec


class G1Kinematics(RobotKinematics):
    def __init__(self, urdf_path, device):
        super().__init__(urdf_path, device, spec=robot_spec())


class G1BatchedKinematics(BatchedKinematics):
    def __init__(self, urdf_path, device):
        super().__init__(urdf_path, device, spec=robot_spec())


class G1LeanKinematics(LeanKinematics):
    def __init__(self, urdf_path, device):
        super().__init__(urdf_path, device, spec=robot_spec())


class G1TrainingKinematics(BoundedKinematics):
    def __init__(self, urdf_path, device, *, chunk_size=4096):
        super().__init__(urdf_path, device, spec=robot_spec(), chunk_size=chunk_size)
