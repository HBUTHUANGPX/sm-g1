"""Historical RX-P2 morphology preset on the shared URDF parser."""
from supermimic.contracts.robot import RobotSpec
from supermimic.math.kinematics import URDFKinematics
from supermimic.robots.rxp2.specification import RXP2_JOINT_NAMES, RXP2_TRACKED_BODY_NAMES
from supermimic.robots.rxp2.specification import robot_spec as rxp2_spec


class RXP2Kinematics(URDFKinematics):
    """Compatibility preset for the original RX-P2 model."""

    def __init__(
        self,
        urdf_path,
        device,
        *,
        joint_names=RXP2_JOINT_NAMES,
        tracked_body_names=RXP2_TRACKED_BODY_NAMES,
        root_body_name="base_link",
        action_dim=27,
    ):
        spec = rxp2_spec()
        if (tuple(joint_names), tuple(tracked_body_names), root_body_name, action_dim) != (
            spec.joint_names,
            spec.tracked_body_names,
            spec.root_body_name,
            len(spec.action_indices),
        ):

            spec = RobotSpec(
                spec.robot_id,
                tuple(joint_names),
                tuple(joint_names[:action_dim]),
                root_body_name,
                tuple(tracked_body_names),
            )
        super().__init__(urdf_path, device, spec=spec)
