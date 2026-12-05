"""G1 configuration of the original SuperMimic ManagerBased environment."""

from isaaclab.utils.configclass import configclass

from supermimic.envs.configs.tracking import TrackingEnvCfg


@configclass
class G1SuperMimicEnvCfg(TrackingEnvCfg):
    self_collisions: bool = True
    backend: str = "ovphysx"
    robot_name: str = "g1"
    action_dim: int = 29
    torso_body_name: str = "torso_link"
    actuator_type: str = "implicit"
    min_delay: int = 0
    max_delay: int = 0


@configclass
class G1RecoveryEnvCfg(G1SuperMimicEnvCfg):
    recovery_enabled: bool = True
    actuator_type: str = "delayed_pd"
    min_delay: int = 0
    max_delay: int = 4
