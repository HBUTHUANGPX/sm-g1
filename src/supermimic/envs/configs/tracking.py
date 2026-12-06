"""Backend selection orthogonal to robot morphology."""

from isaaclab.utils.configclass import configclass

from supermimic.envs.configs.base import SuperMimicEnvCfg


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
            from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

            solver = MJWarpSolverCfg(
                njmax=500, nconmax=128, cone="pyramidal", integrator="implicitfast", use_mujoco_contacts=True
            )
            if self.newton_velocity_limits:
                solver.class_type = "supermimic.envs.newton_velocity_manager:NewtonVelocityLimitedMJWarpManager"
            self.sim.physics = NewtonCfg(solver_cfg=solver, num_substeps=1)
            # Custom delay buffers execute in Lab on every physics tick.
            self.sim.use_newton_actuators = self.actuator_type == "implicit"
            self.scene.robot.spawn.variants = {"Physics": "mujoco"}
            self.scene.env_spacing = 0.0
        else:
            raise ValueError(f"Unknown backend: {self.backend}")


def make_tracking_env(*, cfg=None, robot=None, recipe=None, env_cfg_entry_point=None, **kwargs):
    """Build the original environment from an explicit config or config recipe.

    Gym's config entry point is metadata. Simulator launch and resource ownership
    remain with the caller, exactly as with direct ManagerBased construction.
    """
    from supermimic.envs.evaluation import TrackingEvaluationEnv, TrackingEvaluationEnvCfg
    from supermimic.envs.manager_based import SuperMimicRLEnv

    if cfg is not None:
        if recipe is not None:
            raise ValueError("Pass either cfg or recipe, not both")
        if robot is not None and cfg.robot_name != robot:
            raise ValueError("Robot argument differs from configured robot")
    else:
        values = dict(recipe or {})
        if robot is not None:
            if "robot_name" in values and values["robot_name"] != robot:
                raise ValueError("Robot argument differs from recipe")
            values["robot_name"] = robot
        cfg_type = TrackingEvaluationEnvCfg if values.get("eval_mode", False) else TrackingEnvCfg
        cfg = cfg_type(**values)
    if cfg.eval_mode and not isinstance(cfg, TrackingEvaluationEnvCfg):
        raise ValueError("Evaluation requires TrackingEvaluationEnvCfg or an eval_mode recipe")
    env_type = TrackingEvaluationEnv if cfg.eval_mode else SuperMimicRLEnv
    return env_type(cfg=cfg, **kwargs)
