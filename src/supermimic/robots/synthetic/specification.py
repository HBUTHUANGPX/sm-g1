"""Public five-joint morphology and canonical orders."""
from supermimic.contracts.robot import RobotSpec

JOINTS = ("br_joint", "fl_joint", "mast_joint", "fr_joint", "bl_joint")
ACTIONS = ("fr_joint", "br_joint", "bl_joint", "fl_joint")
SOURCE_ORDER = ("mast_joint", "bl_joint", "fr_joint", "fl_joint", "br_joint")
URDF_ORDER = ("fl", "fr", "bl", "br", "mast")
SIM_ORDER = ("br", "fl", "mast", "bl", "fr")
OFFSETS = {
    "fl": (0.15, 0.12, -0.05),
    "fr": (0.15, -0.12, -0.05),
    "bl": (-0.15, 0.12, -0.05),
    "br": (-0.15, -0.12, -0.05),
    "mast": (0, 0, 0.08),
}


def configured_spec(cfg=None):
    return RobotSpec(
        "synthetic_five",
        JOINTS,
        ACTIONS,
        "root",
        ("br", "root", "mast", "fl", "bl", "fr"),
        fixed_joint_positions=(("mast_joint", 0.2),),
        recovery_anchor="root",
        recovery_feet=("bl", "br"),
        recovery_hands=("fl", "fr"),
        recovery_required_bodies=("mast",),
    )


