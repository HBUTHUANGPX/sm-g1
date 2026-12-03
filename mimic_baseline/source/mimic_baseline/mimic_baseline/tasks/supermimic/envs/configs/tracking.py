"""Backend selection orthogonal to robot morphology."""
from isaaclab.utils.configclass import configclass
from .base import SuperMimicEnvCfg


@configclass
class TrackingEnvCfg(SuperMimicEnvCfg):
    backend: str = "ovphysx"
    self_collisions: bool = True
    newton_velocity_limits: bool = True

    def __post_init__(self):
        super().__post_init__()
        if self.backend == "ovphysx":
            from isaaclab_ov.physics import OvPhysxCfg

            self.sim.physics = OvPhysxCfg()
        elif self.backend == "newton":
            from isaaclab_newton.physics import NewtonCfg, MJWarpSolverCfg

            solver = MJWarpSolverCfg(
                njmax=500, nconmax=128, cone="pyramidal", integrator="implicitfast", use_mujoco_contacts=True
            )
            if self.newton_velocity_limits:
                solver.class_type = (
                    "mimic_baseline.tasks.supermimic.envs.newton_velocity_manager:"
                    "NewtonVelocityLimitedMJWarpManager"
                )
            self.sim.physics = NewtonCfg(solver_cfg=solver, num_substeps=1)
            # Custom delay buffers execute in Lab on every physics tick.
            self.sim.use_newton_actuators = self.actuator_type == "implicit"
            self.scene.robot.spawn.variants = {"Physics": "mujoco"}
            self.scene.env_spacing = 0.0
        else:
            raise ValueError(f"Unknown backend: {self.backend}")
