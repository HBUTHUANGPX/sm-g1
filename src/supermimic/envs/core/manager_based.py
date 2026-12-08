"""Run the Isaac Lab lifecycle with tracking managers and native physics services."""

from __future__ import annotations

import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import TerminationTermCfg

from supermimic.contracts.layouts import TrackingTaskSpec
from supermimic.data.motion import MotionLib
from supermimic.data.reference import StaticReference
from supermimic.envs.actuators.delayed_pd import (
    DelayedPDActuator,
    SuperMimicDelayedPDActuator,
)
from supermimic.envs.configs.base import (
    MDP_MODULE,
    SuperMimicEnvCfg,
    SuperMimicObservationsCfg,
)
from supermimic.envs.core.managers import (
    SuperMimicRewardManager,
    SuperMimicTerminationManager,
)
from supermimic.envs.mdp.commands import canonical_state
from supermimic.envs.mdp.observations import bind_observation_noise
from supermimic.envs.mdp.rewards import bind_reward_terms
from supermimic.envs.physics.randomization import EpisodeRandomization
from supermimic.robots.registry import get_robot
from supermimic.runtime.preparation import validate_mdp_contract
from supermimic.tasks.tracking.mdp import (
    ACTION_LIMIT,
    MDP,
    RewardCfg,
    clip_action,
    flatten_state,
)


class SuperMimicRLEnv(ManagerBasedRLEnv):
    action_limit: float = ACTION_LIMIT
    cfg: SuperMimicEnvCfg

    def __init__(self, cfg, *, motion=None, mdp=None, reference=None, distributed=None, **kwargs):
        command = cfg.commands.motion
        command.reset_noise = cfg.reset_noise
        command.eval_mode = cfg.eval_mode
        command.recovery_enabled = cfg.recovery_enabled
        if cfg.recovery_enabled:
            cfg.terminations.ankle = TerminationTermCfg(func=f"{MDP_MODULE}.terminations:ankle_termination")
            cfg.terminations.wrist = TerminationTermCfg(func=f"{MDP_MODULE}.terminations:wrist_termination")
        if motion is None and mdp is not None:
            motion = mdp.motion
        if motion is None and reference is not None:
            motion = reference.catalog
        if motion is None:

            urdf = cfg.robot_urdf or command.urdf_path
            if not urdf:
                raise ValueError("An explicit robot URDF is required")
            kin = get_robot(cfg.robot_name).kinematics(urdf, cfg.sim.device, cfg=cfg)
            motion = (
                MotionLib.from_yaml(command.motion_file, kin, cfg.sim.device)
                if command.motion_file
                else MotionLib(command.motion_paths, kin, cfg.sim.device)
            )
        if reference is None:
            reference = mdp.reference if mdp is not None else StaticReference(motion)
        if reference.catalog is not motion:
            raise ValueError("Environment and reference must share the same motion catalog")
        if mdp is not None and (mdp.motion is not motion or mdp.reference is not reference):
            raise ValueError("Environment and MDP must share motion and reference")
        if mdp is not None:

            validate_mdp_contract(mdp, motion)
        self.motion = motion
        self.reference = reference
        spec = motion.kin.spec

        expected_spec, expected_layout = TrackingTaskSpec(cfg.goal_joint_names, cfg.tracked_body_names).bind(
            get_robot(cfg.robot_name).specification(cfg)
        )
        if spec != expected_spec or motion.layout != expected_layout:
            raise ValueError("Injected motion robot/task contract differs from environment configuration")
        inactive = set(spec.joint_names) - set(spec.action_joint_names)
        if inactive != {name for name, _ in spec.fixed_joint_positions}:
            raise ValueError(
                "Residual position control requires explicit fixed servo targets for every non-policy joint; passive control is unsupported"
            )
        if cfg.recovery_enabled:
            spec.recovery_indices()  # Fail before simulator startup if roles are absent.
        if motion.action_dim != cfg.action_dim:
            raise ValueError("Motion and environment action dimensions must match")
        self.mdp = mdp or MDP(
            motion.kin,
            motion,
            torch.zeros(len(motion.kin.joint_names), device=cfg.sim.device),
            RewardCfg(
                term_height=cfg.terminations.height.params["threshold"],
                term_tilt=cfg.terminations.tilt.params["threshold"],
            ),
            recovery_enabled=cfg.recovery_enabled,
            reference=reference,
        )
        if self.mdp.recovery_enabled != cfg.recovery_enabled:
            raise ValueError("Environment and MDP recovery_enabled must match")
        self.distributed = distributed
        self._post_state = None
        self._post_bodies = None
        self._tracking_errors = None
        self._reward_terms = None
        self._next_ref_batch = None
        self._obs_state = None
        self._compiled_post_bodies = None
        self._compiled_tracking_errors = None
        self._compiled_reward_terms = None
        self.transition = None
        self._stepping = False
        # One analytic MDP serves real rewards and differentiable imagination.
        bind_reward_terms(cfg.rewards, self.mdp.cfg)
        if cfg.recovery_enabled:
            for term in (cfg.terminations.ankle, cfg.terminations.wrist):
                term.params["threshold"] = self.mdp.mdp_cfg.recovery.endpoint_threshold
        cfg.terminations.height.params["threshold"] = self.mdp.cfg.term_height
        cfg.terminations.tilt.params["threshold"] = self.mdp.cfg.term_tilt
        cfg.observations.supermimic_relative_orientation = (
            SuperMimicObservationsCfg.RelativeOrientationCfg(enable_corruption=not cfg.eval_mode)
            if cfg.actor_relative_orientation
            else None
        )
        bind_observation_noise(cfg.observations, self.mdp.noise_cfg)
        if cfg.eval_mode:
            cfg.observations.supermimic_obs.enable_corruption = False
        if getattr(cfg, "backend", "ovphysx") == "ovphysx":
            cfg.scene.bind_ground_friction(self.mdp.domain_rand_cfg, eval_mode=cfg.eval_mode)
        self._configure_scene(cfg)
        if cfg.actuator_type == "delayed_pd":
            from supermimic.envs.actuators.grouped_actuators import group_delayed_pd_actuators

            group_delayed_pd_actuators(cfg)
        super().__init__(cfg, **kwargs)

    def _configure_scene(self, cfg):
        pass

    def load_managers(self):
        self.xi = torch.zeros(self.num_envs, self.mdp.layout.xi_dim, device=self.device)
        self.action_scale = torch.tensor(self.cfg.action_scale, device=self.device)
        robot = self.scene["robot"]
        torso_id = robot.find_bodies(self.cfg.torso_body_name, preserve_order=True)[0][0]
        self.randomization = EpisodeRandomization(
            robot,
            self.xi,
            torso_id,
            eval_mode=self.cfg.eval_mode,
            layout=self.mdp.layout,
            ranges=self.mdp.domain_rand_cfg,
            physics_manager=self.sim.physics_manager if getattr(self.cfg, "backend", None) == "newton" else None,
        )
        self._previous_action = torch.zeros(self.num_envs, self.cfg.action_dim, device=self.device)
        super().load_managers()
        # Preserve Lab's manager initialization and physics loop. Only the
        # task-specific post-reward/pre-reset hook differs.
        self.reward_manager = SuperMimicRewardManager(self.cfg.rewards, self)
        if self.recovery_enabled:
            self.termination_manager = SuperMimicTerminationManager(self.cfg.terminations, self)

    def state(self):
        return canonical_state(self)

    def reference_address(self):
        return self.command_manager.get_term("motion").reference_address()

    def reference_batch(self, goal_frames=0, bodies=False):
        return self.command_manager.get_term("motion").reference_batch(goal_frames=goal_frames, bodies=bodies)

    def post_state(self):
        if self._post_state is None:
            self._post_state = self.state()
        return self._post_state

    def next_ref_batch(self):
        if self._next_ref_batch is None:
            self._next_ref_batch = self.command_manager.get_term("motion").next_reference_batch(bodies=True)
        return self._next_ref_batch

    def obs_state(self):
        if self._obs_state is None:
            self._obs_state = self.state()
        return self._obs_state

    def post_bodies(self):
        if self._post_bodies is None:
            st = self.post_state()
            if st[0].is_cuda:
                if self._compiled_post_bodies is None:
                    self._compiled_post_bodies = torch.compile(self.mdp.kin.forward)
                with torch.no_grad():
                    self._post_bodies = self._compiled_post_bodies(*st)
            else:
                self._post_bodies = self.mdp.kin.forward(*st)
        return self._post_bodies

    def tracking_errors(self):
        if self._tracking_errors is None:
            st = self.post_state()
            ref = self.next_ref_batch()
            bodies = self.post_bodies()
            if st[0].is_cuda:
                if self._compiled_tracking_errors is None:
                    self._compiled_tracking_errors = torch.compile(self.mdp.tracking_errors)
                with torch.no_grad():
                    self._tracking_errors = self._compiled_tracking_errors(st, ref, body_state=bodies)
            else:
                self._tracking_errors = self.mdp.tracking_errors(st, ref, body_state=bodies)
        return self._tracking_errors

    def reward_terms(self):
        if self._reward_terms is None:
            st = self.post_state()
            ref = self.next_ref_batch()
            bodies = self.post_bodies()
            act = self.action_manager.action
            a_prev = self._previous_action
            if st[0].is_cuda:
                if self._compiled_reward_terms is None:
                    mdp = self.mdp
                    def _rew_terms(st_, ref_, act_, a_prev_, bodies_):
                        r_, t = mdp.reward(st_, ref_, act_, a_prev_, terms=True, body_state=bodies_)
                        return (
                            r_, t["track"], t["e_body_pos"], t["e_body_ori"],
                            t["e_body_linvel"], t["e_body_angvel"],
                            t["e_root_pos"], t["e_root_ori"],
                            t["action_rate"], t["joint_limit"],
                        )
                    self._compiled_reward_terms = torch.compile(_rew_terms)
                with torch.no_grad():
                    vals = self._compiled_reward_terms(st, ref, act, a_prev, bodies)
                self._reward_total = vals[0]
                self._reward_terms = dict(zip(
                    ("track", "e_body_pos", "e_body_ori", "e_body_linvel", "e_body_angvel",
                     "e_root_pos", "e_root_ori", "action_rate", "joint_limit"),
                    vals[1:],
                ))
            else:
                _, self._reward_terms = self.mdp.reward(
                    st, ref, act, a_prev, terms=True,
                    **({"body_state": bodies} if self.recovery_enabled else {}),
                )
        return self._reward_terms

    def step(self, action):
        action = clip_action(action, self.action_limit)
        self._post_state = None
        self._post_bodies = None
        self._tracking_errors = None
        self._reward_terms = None
        self._next_ref_batch = None
        self._obs_state = None
        self._previous_action.copy_(self.action_manager.action)
        ref_id, ref_phase = (value.clone() for value in self.reference_address())
        scene_id = self.reference.sample(ref_id, ref_phase).scene_id.clone()
        self.transition = {
            "s": flatten_state(self.state()),
            "a_prev": self._previous_action.clone(),
            "f": self.f.clone(),
            "xi": self.xi.clone(),
            "ep_step": self.episode_length_buf.clone(),
            "ref_id": ref_id,
            "ref_phase": ref_phase,
            "scene_id": scene_id,
        }
        controller = self.command_manager.get_term("motion").plan_controller
        if controller is not None:
            self.transition["generated_source"] = controller.enabled.clone()
        if self.recovery_enabled:
            self.transition["recovery_role"] = self.recovery_role.clone()
        self._capture_start_perception()
        self._stepping = True
        try:
            return super().step(action)
        finally:
            self._stepping = False

    def init_graphed_step_buffers(self):
        """Allocate static transition buffers for CUDA-graphed collection."""
        if getattr(self, "_static_transition", None) is not None:
            return self._static_transition
        ref_id, ref_phase = self.reference_address()
        scene_id = self.reference.sample(ref_id, ref_phase).scene_id
        s0 = flatten_state(self.obs_state())
        buf = {
            "s": s0.clone(),
            "s1": s0.clone(),
            "a": self.action_manager.action.clone(),
            "a_prev": self._previous_action.clone(),
            "f": self.f.clone(),
            "xi": self.xi.clone(),
            "ep_step": self.episode_length_buf.clone(),
            "ref_id": ref_id.clone(),
            "ref_phase": ref_phase.clone(),
            "scene_id": scene_id.clone(),
            "r": torch.zeros(self.num_envs, device=self.device),
            "term": torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
            "done": torch.zeros(self.num_envs, device=self.device, dtype=torch.bool),
        }
        if self.recovery_enabled:
            buf["recovery_role"] = self.recovery_role.clone()
        self._static_transition = buf
        return buf

    @torch.no_grad()
    def step_pre_sim(self, action: torch.Tensor, state=None) -> None:
        """Graph-capturable pre-physics step: snapshot pre-state and process action."""
        action = clip_action(action, self.action_limit)
        self._previous_action.copy_(self.action_manager.action)
        buf = self._static_transition
        buf["s"].copy_(flatten_state(self.state() if state is None else state))
        buf["a_prev"].copy_(self._previous_action)
        buf["f"].copy_(self.f)
        buf["xi"].copy_(self.xi)
        buf["ep_step"].copy_(self.episode_length_buf)
        ref_id, ref_phase = self.reference_address()
        buf["ref_id"].copy_(ref_id)
        buf["ref_phase"].copy_(ref_phase)
        buf["scene_id"].copy_(self.reference.sample(ref_id, ref_phase).scene_id)
        if self.recovery_enabled:
            buf["recovery_role"].copy_(self.recovery_role)
        self.action_manager.process_action(action)

    def step_sim(self) -> None:
        """Execute physics decimation substeps (uses Newton internal Warp CUDA Graph)."""
        steps_per_call = self.cfg.decimation if self._physics_handles_decimation else 1
        for _ in range(self.cfg.decimation // steps_per_call):
            self._sim_step_counter += steps_per_call
            self.action_manager.apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.physics_dt * steps_per_call)

    @torch.no_grad()
    def _reset_masked(self, reset_mask: torch.Tensor) -> None:
        """Zero-sync masked reset across episode counter, actuators, calibration, actions, and command."""
        self.episode_length_buf.copy_(torch.where(reset_mask, 0, self.episode_length_buf))
        for actuator in self.scene["robot"].actuators.values():
            if hasattr(actuator, "reset_masked"):
                actuator.reset_masked(reset_mask)
        self.randomization.resample_calibration_masked(reset_mask)
        self.action_manager._action.copy_(torch.where(reset_mask[:, None], 0.0, self.action_manager._action))
        for term in self.action_manager._terms.values():
            if hasattr(term, "reset_masked"):
                term.reset_masked(reset_mask)
        self.command_manager.get_term("motion").resample_masked(reset_mask)

    @torch.no_grad()
    def step_post_sim(self) -> dict[str, torch.Tensor]:
        """Graph-capturable post-physics step: term, reward, masked reset, command, obs."""
        self._post_state = None
        self._post_bodies = None
        self._tracking_errors = None
        self._reward_terms = None
        self._next_ref_batch = None
        self._obs_state = None
        self.episode_length_buf.add_(1)
        self.reset_buf.copy_(self.termination_manager.compute())
        terminated = self.termination_manager.terminated
        truncated = self.termination_manager.time_outs
        terms = self.reward_terms()
        reward = self._reward_total
        self.reward_buf.copy_(reward)

        buf = self._static_transition
        buf["s1"].copy_(flatten_state(self.post_state()))
        buf["a"].copy_(self.action_manager.action)
        buf["r"].copy_(reward)
        buf["term"].copy_(terminated)
        buf["done"].copy_(terminated | truncated)

        cmd = self.command_manager.get_term("motion")
        cmd.record_step_graph_safe(reward, terminated, truncated, terms["track"])
        self._reset_masked(self.reset_buf)
        cmd._update_command()
        self._obs_state = None
        obs = self.observation_manager.compute()
        for k, v in obs.items():
            if k in self.obs_buf:
                self.obs_buf[k].copy_(v)
            else:
                self.obs_buf[k] = v
        return buf

    def _reset_idx(self, env_ids):
        if isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        # Evaluation records failures but continues the same physical rollout.
        # Explicit reset/reset_frames still initialize the requested trials.
        if self.cfg.eval_mode and self._stepping:
            return
        super()._reset_idx(env_ids)
        self._reset_sensors(env_ids)
        self._obs_state = None

    def reset(self, seed=None, env_ids=None, options=None):
        # The base reset writes ALL articulations, including non-reset rows.
        # Suppress only delay advancement; keep Lab's reset/render/obs lifecycle.
        actuators = [
            actuator
            for actuator in self.scene["robot"].actuators.values()
            if isinstance(actuator, (SuperMimicDelayedPDActuator, DelayedPDActuator))
        ]
        for actuator in actuators:
            actuator.reset_sync_only = True
        self._obs_state = None
        try:
            return super().reset(seed=seed, env_ids=env_ids, options=options)
        finally:
            for actuator in actuators:
                actuator.reset_sync_only = False

    def _reset_sensors(self, env_ids):
        pass

    def write_root_link_velocity(self, velocity, env_ids):
        robot = self.scene["robot"]
        robot.write_root_link_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
        # The pinned PhysX backend requires its converted COM buffer to be
        # submitted after the link setter. Keep the baseline correction.
        robot.write_root_com_velocity_to_sim_index(
            root_velocity=robot.data.root_com_vel_w.torch[env_ids].clone(),
            env_ids=env_ids,
        )

    def _finish_transition(self, reward):
        terminated = self.termination_manager.terminated.clone()
        truncated = self.termination_manager.time_outs.clone()
        self.transition.update(
            s1=flatten_state(self.post_state()),
            a=self.action_manager.action.clone(),
            r=reward.clone(),
            term=terminated,
            done=terminated | truncated,
            terms=self.reward_terms(),
        )
        self._capture_end_perception()
        metrics = self.command_manager.get_term("motion").record_step(
            reward, terminated, truncated, self.reward_terms()["track"]
        )
        if metrics:
            self.transition.update(metrics)

    def _capture_start_perception(self):
        pass

    def _capture_end_perception(self):
        pass

    def bind_motion_terrain(self, motion_ids, env_ids):
        pass

    def reset_frames(self, env_ids, frames):
        self.command_manager.get_term("motion").set_pending_frames(frames)
        return self.reset(env_ids=env_ids)

    @property
    def f(self):
        return self.command_manager.get_term("motion").time_steps

    @property
    def recovery_role(self):
        return self.command_manager.get_term("motion").recovery_role

    @property
    def recovery_enabled(self):
        return self.cfg.recovery_enabled

    @property
    def a_prev(self):
        return self.action_manager.action

    @property
    def default_q(self):
        return self.command_manager.get_term("motion").default_q

    @property
    def sampler(self):
        return self.command_manager.get_term("motion").sampler


# Keep the established module API while loading optional perception only on demand.


def __getattr__(name):
    if name in ("SuperMimicErpEnvCfg", "SuperMimicErpRLEnv"):

        from supermimic.envs import perception

        return getattr(perception, name)
    raise AttributeError(name)
