"""SuperMimic reference playback and mastery-weighted bin sampling.

Static playback keeps :class:`supermimic.data.motion.MotionLib` global frame indices for
sampler and replay bookkeeping. Reference values come from structured samples
of the provider shared by the environment and analytic MDP.

The command records bin attempts before autoreset. The sampler owns the bounded
distribution shared by real resets and the two replay sampling policies.
"""

from __future__ import annotations

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils.configclass import configclass

from supermimic.data.sampling import MasterySampler
from supermimic.envs.physics.collision_bounds import read_collision_bounds, terrain_clearance_lift
from supermimic.math.rotations import axis_angle_to_mat, mat_to_quat, quat_to_mat, rotate_vec, so3_exp, yaw_mat
from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG, ResetNoiseCfg
from supermimic.tasks.tracking.recovery import RecoveryPlacement


class SuperMimicMotionCommand(CommandTerm):
    """Reference playback, mastery-weighted reset sampling and terrain binding."""

    cfg: SuperMimicMotionCommandCfg

    def __init__(self, cfg: SuperMimicMotionCommandCfg, env):
        if not 0.0 < cfg.gamma < 1.0:
            raise ValueError(f"gamma must lie in (0,1), got {cfg.gamma}.")
        if cfg.goal_frames < 1:
            raise ValueError("goal_frames must be positive.")
        for name in ("motion", "reference", "mdp", "xi", "randomization"):
            if getattr(env, name, None) is None:
                raise ValueError(f"env.{name} must be initialized before the motion command.")
        super().__init__(cfg, env)
        self.motion = env.motion
        self.reference = env.reference
        self.static_reference = env.reference
        self.plan_controller = None
        self.mdp = env.mdp
        self.layout = self.mdp.layout
        self.fixed_indices = tuple(i for i in range(self.layout.num_joints) if i not in self.layout.action_indices)
        if self.motion.num_frames < 2:
            raise ValueError("SuperMimic requires at least two reference frames.")
        if self.mdp.motion is not self.motion or self.reference.catalog is not self.motion:
            raise ValueError("env.mdp and the command must share env.motion.")
        if self.mdp.reference is not self.reference:
            raise ValueError("env.mdp and the command must share env.reference.")

        self.robot = env.scene[cfg.asset_name]
        joint_ids, joint_names = self.robot.find_joints(list(self.mdp.kin.joint_names), preserve_order=True)
        if tuple(joint_names) != tuple(self.mdp.kin.joint_names):
            raise RuntimeError(f"Robot joint mapping differs from the canonical joint order: {tuple(joint_names)!r}.")
        self.joint_ids = torch.tensor(joint_ids, dtype=torch.int32, device=self.device)
        inv = [0] * len(joint_ids)
        for canon_i, sim_i in enumerate(joint_ids):
            inv[int(sim_i)] = canon_i
        self._inv_joint_ids = torch.tensor(inv, dtype=torch.long, device=self.device)
        self._graph_ep_len_sum = torch.zeros((), device=self.device)
        self._graph_ep_ret_norm_sum = torch.zeros((), device=self.device)
        self._graph_ep_done_count = torch.zeros((), device=self.device)
        self.default_q = self.robot.data.default_joint_pos.torch[0, self.joint_ids].clone()
        for name, value in self.mdp.kin.spec.fixed_joint_positions:
            actual = self.default_q[self.mdp.kin.joint_names.index(name)]
            if not torch.isclose(actual, actual.new_tensor(value), atol=1e-6, rtol=0):
                raise ValueError(f"Asset fixed servo default differs from robot specification: {name}")
        self.mdp.default_q = self.default_q
        self._fixed_idx = torch.tensor(self.fixed_indices, dtype=torch.long, device=self.device)
        self._fixed_default_q = self.default_q[self._fixed_idx]
        # Reset events own randomization; the command only reads that same context.
        self.xi = env.xi
        self.randomization = env.randomization
        self.gamma = cfg.gamma
        self.eval_mode = cfg.eval_mode
        self.reset_noise = bool(cfg.reset_noise and not cfg.eval_mode)
        self.recovery_enabled = bool(cfg.recovery_enabled)
        self.recovery_role = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if self.recovery_enabled and self.reset_noise:

            self._recovery_placement = RecoveryPlacement(
                self.mdp.kin,
                self.robot.cfg.spawn.usd_path,
                physics_variant="mujoco" if getattr(env.cfg, "backend", None) == "newton" else None,
                recovery_cfg=self.mdp.mdp_cfg.recovery,
                read_collision_bounds=read_collision_bounds, terrain_clearance_lift=terrain_clearance_lift,
            )
            self._recovery_roll_axis = self.default_q.new_tensor((1.0, 0.0, 0.0))
            self._recovery_pitch_axis = self.default_q.new_tensor((0.0, 1.0, 0.0))

        self.time_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.start_bin = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.ep_ret = torch.zeros(self.num_envs, device=self.device)
        self._pending_frames: torch.Tensor | None = None
        self.last_episode_metrics: dict[str, torch.Tensor] = {}

        distributed = getattr(env, "distributed", None)
        self.sampler = MasterySampler(
            self.motion,
            self.num_envs,
            self.device,
            distributed=bool(getattr(distributed, "enabled", False)),
        )
        self.metrics["sample_bin"] = torch.zeros(self.num_envs, device=self.device)

    # -- sampling -------------------------------------------------------------

    @property
    def command(self) -> torch.Tensor:
        """Reference state for the current frame, shaped ``(N, 58)``."""
        now = self.reference_batch().now
        return torch.cat((now.q, now.qd), dim=-1)

    def reference_address(self):
        """Translate static global-frame bookkeeping into a provider address."""
        if self.plan_controller is not None:
            return self._reference_ids, self._reference_phases
        return self.reference.locate(self.time_steps)

    def install_plan_controller(self, controller):
        """Keep a pre-action clock independent of Lab's episode counter update."""
        self._reference_ids, self._reference_phases = self.static_reference.locate(self.time_steps)
        self.plan_controller = controller
        self.reference = controller.reference
        self._env.reference = self.reference
        self.mdp.reference = self.reference

    def reference_batch(self, goal_frames=0, bodies=False):
        """Sample the current static playback phase without advancing it."""
        plan_ids, offsets = self.reference_address()
        return self.reference.sample(plan_ids, offsets, goal_frames=goal_frames, bodies=bodies)

    def next_reference_batch(self, bodies=False):
        """Sample the post-physics phase before the command clock advances."""
        plan_ids, offsets = self.reference_address()
        return self.reference.sample(plan_ids, offsets + 1, bodies=bodies)

    def sample_frames(self, count: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sampler.sample_frames(count)

    def set_pending_frames(self, frames: torch.Tensor) -> None:
        """Seed the next reset with explicit frames (evaluation trials)."""
        frames = frames.to(device=self.device, dtype=torch.long)
        if frames.ndim != 1 or torch.any((frames < 0) | (frames >= self.motion.num_frames)):
            raise ValueError("Pending frames must be a vector of valid global frame indices.")
        self._pending_frames = frames.clone()

    # -- CommandTerm interface ------------------------------------------------

    def reset(self, env_ids=None) -> dict[str, float]:
        if env_ids is None or isinstance(env_ids, slice):
            selection = slice(None) if env_ids is None else env_ids
            env_ids = torch.arange(self.num_envs, device=self.device)[selection]
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return {}
        if self._pending_frames is not None and self._pending_frames.numel() != env_ids.numel():
            raise ValueError("Pending frame count must match the reset environment count.")
        return super().reset(env_ids)

    def _resample_command(self, env_ids) -> None:
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        count = env_ids.numel()
        if count == 0:
            return
        if self._pending_frames is not None:
            if self._pending_frames.numel() != count:
                raise ValueError("Pending frame count must match the reset environment count.")
            frames = self._pending_frames
            bins = self.motion.frame_bin[frames]
            self._pending_frames = None
        else:
            frames, bins = self.sample_frames(count)

        plan_ids, offsets = self.static_reference.locate(frames)
        sample = self.static_reference.sample(plan_ids, offsets)
        motion_ids = sample.scene_id
        self._env.bind_motion_terrain(motion_ids, env_ids)
        self._write_reset_state(frames, env_ids, reference=sample.now)

        self.time_steps[env_ids] = frames
        self.start_bin[env_ids] = bins
        self.ep_ret[env_ids] = 0.0
        self.sampler.reset(env_ids, frames)
        self.metrics["sample_bin"][env_ids] = bins.float()
        if self.plan_controller is not None:
            self.plan_controller.reset(env_ids)
            self._reference_ids[env_ids] = plan_ids
            self._reference_phases[env_ids] = offsets

    def _write_reset_state(self, frames: torch.Tensor, env_ids: torch.Tensor, *, reference=None) -> None:

        if reference is None:
            plan_ids, offsets = self.static_reference.locate(frames)
            reference = self.static_reference.sample(plan_ids, offsets).now
        p, rotation, velocity, angular_velocity, joint_pos, joint_vel = reference.state
        count = env_ids.numel()
        device = p.device

        if p.is_cuda and self.reset_noise:
            fn = getattr(self, "_compiled_reset_pose", None)
            if fn is None:
                rnc = self.cfg.reset_noise_cfg
                rec_enabled = bool(self.recovery_enabled)
                rec_prob = float(self.mdp.mdp_cfg.recovery.reset_probability) if rec_enabled else 0.0
                pitch_axis = self._recovery_pitch_axis
                roll_axis = self._recovery_roll_axis
                q_lo = self.mdp.kin.q_lo
                q_hi = self.mdp.kin.q_hi
                pos_s = torch.tensor([rnc.pos_xy, rnc.pos_xy, rnc.pos_z], device=device)
                rot_s = torch.tensor([rnc.rot[0], rnc.rot[1], rnc.rot[2]], device=device)
                vel_s = torch.tensor([rnc.vel_xy, rnc.vel_xy, rnc.vel_z], device=device)
                ang_s = torch.tensor([rnc.ang_vel[0], rnc.ang_vel[1], rnc.ang_vel[2]], device=device)
                jnt_s = float(rnc.joint)

                def _reset_pose_impl(ref_p, ref_R, ref_v, ref_w, ref_q, ref_qd):
                    c = ref_p.shape[0]
                    u = torch.empty((c, 12), device=ref_p.device, dtype=ref_p.dtype).uniform_(-1.0, 1.0)
                    p_ = ref_p + u[:, 0:3] * pos_s
                    rot_ = so3_exp(u[:, 3:6] * rot_s) @ ref_R
                    v_ = ref_v + u[:, 6:9] * vel_s
                    w_ = ref_w + u[:, 9:12] * ang_s
                    q_ = ref_q + torch.empty_like(ref_q).uniform_(-jnt_s, jnt_s)
                    qd_ = ref_qd
                    if rec_enabled:
                        role_ = torch.rand(c, device=ref_p.device) < rec_prob
                        rp = torch.empty((c, 2), device=ref_p.device, dtype=ref_p.dtype).uniform_(-torch.pi, torch.pi)
                        rec_R = yaw_mat(ref_R) @ axis_angle_to_mat(pitch_axis, rp[:, 1]) @ axis_angle_to_mat(roll_axis, rp[:, 0])
                        rec_q = ref_q + torch.empty_like(ref_q).uniform_(-0.2, 0.2)
                        p_ = torch.where(role_[:, None], ref_p, p_)
                        rot_ = torch.where(role_[:, None, None], rec_R, rot_)
                        q_ = torch.where(role_[:, None], rec_q, q_)
                        v_ = torch.where(role_[:, None], 0.0, v_)
                        w_ = torch.where(role_[:, None], 0.0, w_)
                        qd_ = torch.where(role_[:, None], 0.0, qd_)
                    else:
                        role_ = torch.zeros(c, device=ref_p.device, dtype=torch.bool)
                    q_ = torch.clamp(q_, q_lo, q_hi)
                    return p_, rot_, v_, w_, q_, qd_, role_

                fn = torch.compile(_reset_pose_impl, dynamic=True)
                self._compiled_reset_pose = fn
            with torch.no_grad():
                p, rotation, velocity, angular_velocity, joint_pos, joint_vel, role = fn(
                    p, rotation, velocity, angular_velocity, joint_pos, joint_vel
                )
            self.recovery_role[env_ids] = role
        else:
            p, rotation, velocity, angular_velocity, joint_pos, joint_vel = (value.clone() for value in reference.state)
            if self.reset_noise:
                p = p + torch.stack(
                    (
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.pos_xy, self.cfg.reset_noise_cfg.pos_xy),
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.pos_xy, self.cfg.reset_noise_cfg.pos_xy),
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.pos_z, self.cfg.reset_noise_cfg.pos_z),
                    ),
                    dim=-1,
                )
                rotation_offset = torch.stack(
                    (
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.rot[0], self.cfg.reset_noise_cfg.rot[0]),
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.rot[1], self.cfg.reset_noise_cfg.rot[1]),
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.rot[2], self.cfg.reset_noise_cfg.rot[2]),
                    ),
                    dim=-1,
                )
                rotation = so3_exp(rotation_offset) @ rotation
                velocity = velocity + torch.stack(
                    (
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.vel_xy, self.cfg.reset_noise_cfg.vel_xy),
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.vel_xy, self.cfg.reset_noise_cfg.vel_xy),
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.vel_z, self.cfg.reset_noise_cfg.vel_z),
                    ),
                    dim=-1,
                )
                angular_velocity = angular_velocity + torch.stack(
                    (
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.ang_vel[0], self.cfg.reset_noise_cfg.ang_vel[0]),
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.ang_vel[1], self.cfg.reset_noise_cfg.ang_vel[1]),
                        torch.empty(count, device=device).uniform_(-self.cfg.reset_noise_cfg.ang_vel[2], self.cfg.reset_noise_cfg.ang_vel[2]),
                    ),
                    dim=-1,
                )
                joint_pos = joint_pos + torch.empty_like(joint_pos).uniform_(-self.cfg.reset_noise_cfg.joint, self.cfg.reset_noise_cfg.joint)
            self.recovery_role[env_ids] = False
            if self.recovery_enabled and self.reset_noise:
                recovery_cfg = self.mdp.mdp_cfg.recovery

                role = torch.rand(count, device=device) < recovery_cfg.reset_probability
                self.recovery_role[env_ids] = role
                roll_pitch = torch.empty(count, 2, device=device).uniform_(-torch.pi, torch.pi)
                recovered_rotation = (
                    yaw_mat(reference.R)
                    @ axis_angle_to_mat(self._recovery_pitch_axis, roll_pitch[:, 1])
                    @ axis_angle_to_mat(self._recovery_roll_axis, roll_pitch[:, 0])
                )
                recovered_joints = reference.q + torch.empty_like(joint_pos).uniform_(-0.2, 0.2)
                p = torch.where(role[:, None], reference.p, p)
                rotation = torch.where(role[:, None, None], recovered_rotation, rotation)
                joint_pos = torch.where(role[:, None], recovered_joints, joint_pos)
                velocity = torch.where(role[:, None], 0.0, velocity)
                angular_velocity = torch.where(role[:, None], 0.0, angular_velocity)
                joint_vel = torch.where(role[:, None], 0.0, joint_vel)
            joint_pos = torch.maximum(torch.minimum(joint_pos, self.mdp.kin.q_hi), self.mdp.kin.q_lo)
        # Fixed servos are explicit morphology, not a suffix of policy joints.
        if self.fixed_indices:
            joint_pos[:, self._fixed_idx] = self._fixed_default_q
            joint_vel[:, self._fixed_idx] = 0.0
            calibration = self.xi[env_ids, self.layout.calibration].clone()
            calibration[:, self._fixed_idx] = 0.0
            self.xi[env_ids, self.layout.calibration] = calibration

        if self.recovery_enabled and self.reset_noise:
            origins = self._env.scene.env_origins[env_ids]
            terrain = getattr(self._env.scene, "terrain", None)
            geometry = {}
            if hasattr(terrain, "assignment"):
                scenes = terrain.assignment.scene_ids[env_ids]
                scene_origins = terrain.scene_origins[env_ids]
                geometry = {
                    "obstacles": terrain.obstacle_bounds[scenes] + scene_origins[:, None, None],
                    "floor_z": terrain.floor_z[scenes] + scene_origins[:, 2],
                }
            else:
                geometry["floor_z"] = origins[:, 2]
            candidate = (
                self._recovery_placement.place(
                    p + origins,
                    rotation,
                    joint_pos,
                    **geometry,
                )
                - origins
            )
            p = torch.where(role[:, None], candidate, p)

        if not self.eval_mode:
            # Ordinary resets need clearance after pose noise; recovery already
            # places its collision bounds above the floor and terrain.
            p[:, 2] += (~self.recovery_role[env_ids]) * self.cfg.reset_height_offset

        quaternion_wxyz = mat_to_quat(rotation)
        root_pose = torch.cat(
            (
                p + self._env.scene.env_origins[env_ids],
                quaternion_wxyz[:, 1:4],
                quaternion_wxyz[:, 0:1],
            ),
            dim=-1,
        )
        # Indexed Warp writes consume int32 without converting torch int64 IDs.
        env_ids32 = env_ids.to(dtype=torch.int32)
        self.robot.write_root_link_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids32)
        self.robot.write_root_link_velocity_to_sim_index(
            root_velocity=torch.cat((velocity, angular_velocity), dim=-1),
            env_ids=env_ids32,
        )
        # The pinned link setter computes COM velocity but submits the link buffer
        # to PhysX. Resubmit its converted COM buffer (Newton already writes both).
        if getattr(self._env.cfg, "backend", None) != "newton":
            self.robot.write_root_com_velocity_to_sim_index(
                root_velocity=self.robot.data.root_com_vel_w.torch[env_ids].clone(),
                env_ids=env_ids32,
            )
        self.robot.write_joint_position_to_sim_index(
            position=joint_pos,
            joint_ids=self.joint_ids,
            env_ids=env_ids32,
        )
        self.robot.write_joint_velocity_to_sim_index(
            velocity=joint_vel,
            joint_ids=self.joint_ids,
            env_ids=env_ids32,
        )
        self.robot.set_joint_position_target_index(
            target=self.default_q + self.xi[env_ids, self.layout.calibration],
            joint_ids=self.joint_ids,
            env_ids=env_ids32,
        )

    def _update_command(self) -> None:
        # Autoreset has installed new frames and zeroed episode lengths before
        # the base environment calls command_manager.compute().
        just_reset = self._env.episode_length_buf == 0
        if self.plan_controller is None:
            next_steps = self.next_reference_batch().source_frame
            self.time_steps.copy_(torch.where(just_reset, self.time_steps, next_steps))
        else:
            # This clock belongs only to the static catalog. A generated
            # provider needs no global frame metadata at all.
            plans, offsets = self.static_reference.locate(self.time_steps)
            next_steps = self.static_reference.sample(plans, offsets + 1).source_frame
            advance_static = ~just_reset & (self._reference_ids >= 0)
            self.time_steps.copy_(torch.where(advance_static, next_steps, self.time_steps))
        if self.plan_controller is not None:
            self._reference_phases.add_((~just_reset).long())

    def _update_metrics(self) -> None:
        self.metrics["sample_bin"][:] = self.start_bin.float()

    # -- algorithm-facing helpers --------------------------------------------

    def next_frame(self) -> torch.Tensor:
        """Static source-frame metadata for the post-physics reference."""
        return self.next_reference_batch().source_frame

    def at_clip_end(self) -> torch.Tensor:
        """Test the post-physics frame before CommandManager advances playback."""
        finished = self.next_reference_batch().expiry.episode_end
        if self.plan_controller is not None:
            finished = finished & ~self.plan_controller.enabled
        return finished

    def compute_goal(self, env) -> torch.Tensor:
        """Future motion reference window, shape (N, goal_frames * 69)."""
        return self.reference_batch(goal_frames=self.cfg.goal_frames).goal()

    def mean_bin_mastery(self) -> torch.Tensor:
        return self.sampler.mastery.mean()

    def mean_reset_frame(self) -> torch.Tensor:
        """Scalar mean of current frame indices (for logging)."""
        return self.time_steps.float().mean()

    @torch.no_grad()
    @torch.no_grad()
    def resample_masked(self, reset_mask: torch.Tensor) -> None:
        """Graph-safe masked reset for all environments (zero nonzero(), zero host sync)."""
        import warp as wp

        frames, bins = self.sampler.sample_frames_graph_safe(self.num_envs)
        plan_ids, offsets = self.static_reference.locate(frames)
        reference = self.static_reference.sample(plan_ids, offsets).now
        p, rotation, velocity, angular_velocity, joint_pos, joint_vel = reference.state

        if p.is_cuda and self.reset_noise:
            fn = getattr(self, "_compiled_reset_pose", None)
            if fn is None:
                # Reuse the same compiled pose generator as _write_reset_state
                rnc = self.cfg.reset_noise_cfg
                rec_enabled = bool(self.recovery_enabled)
                rec_prob = float(self.mdp.mdp_cfg.recovery.reset_probability) if rec_enabled else 0.0
                pitch_axis = self._recovery_pitch_axis
                roll_axis = self._recovery_roll_axis
                q_lo = self.mdp.kin.q_lo
                q_hi = self.mdp.kin.q_hi
                pos_s = torch.tensor([rnc.pos_xy, rnc.pos_xy, rnc.pos_z], device=self.device)
                rot_s = torch.tensor([rnc.rot[0], rnc.rot[1], rnc.rot[2]], device=self.device)
                vel_s = torch.tensor([rnc.vel_xy, rnc.vel_xy, rnc.vel_z], device=self.device)
                ang_s = torch.tensor([rnc.ang_vel[0], rnc.ang_vel[1], rnc.ang_vel[2]], device=self.device)
                jnt_s = float(rnc.joint)

                def _reset_pose_impl(ref_p, ref_R, ref_v, ref_w, ref_q, ref_qd):
                    c = ref_p.shape[0]
                    u = torch.empty((c, 12), device=ref_p.device, dtype=ref_p.dtype).uniform_(-1.0, 1.0)
                    p_ = ref_p + u[:, 0:3] * pos_s
                    rot_ = so3_exp(u[:, 3:6] * rot_s) @ ref_R
                    v_ = ref_v + u[:, 6:9] * vel_s
                    w_ = ref_w + u[:, 9:12] * ang_s
                    q_ = ref_q + torch.empty_like(ref_q).uniform_(-jnt_s, jnt_s)
                    qd_ = ref_qd
                    if rec_enabled:
                        role_ = torch.rand(c, device=ref_p.device) < rec_prob
                        rp = torch.empty((c, 2), device=ref_p.device, dtype=ref_p.dtype).uniform_(-torch.pi, torch.pi)
                        rec_R = yaw_mat(ref_R) @ axis_angle_to_mat(pitch_axis, rp[:, 1]) @ axis_angle_to_mat(roll_axis, rp[:, 0])
                        rec_q = ref_q + torch.empty_like(ref_q).uniform_(-0.2, 0.2)
                        p_ = torch.where(role_[:, None], ref_p, p_)
                        rot_ = torch.where(role_[:, None, None], rec_R, rot_)
                        q_ = torch.where(role_[:, None], rec_q, q_)
                        v_ = torch.where(role_[:, None], 0.0, v_)
                        w_ = torch.where(role_[:, None], 0.0, w_)
                        qd_ = torch.where(role_[:, None], 0.0, qd_)
                    else:
                        role_ = torch.zeros(c, device=ref_p.device, dtype=torch.bool)
                    q_ = torch.clamp(q_, q_lo, q_hi)
                    return p_, rot_, v_, w_, q_, qd_, role_

                fn = torch.compile(_reset_pose_impl, dynamic=True)
                self._compiled_reset_pose = fn
            p, rotation, velocity, angular_velocity, joint_pos, joint_vel, role = fn(
                p, rotation, velocity, angular_velocity, joint_pos, joint_vel
            )
        else:
            role = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
            joint_pos = torch.clamp(joint_pos, self.mdp.kin.q_lo, self.mdp.kin.q_hi)

        if self.fixed_indices:
            joint_pos = joint_pos.clone()
            joint_vel = joint_vel.clone()
            joint_pos[:, self._fixed_idx] = self._fixed_default_q
            joint_vel[:, self._fixed_idx] = 0.0
            cal = self.xi[:, self.layout.calibration]
            cal[:, self._fixed_idx] = 0.0

        origins = self._env.scene.env_origins
        if self.recovery_enabled and self.reset_noise:
            candidate = (
                self._recovery_placement.place(p + origins, rotation, joint_pos, floor_z=origins[:, 2]) - origins
            )
            p = torch.where(role[:, None], candidate, p)

        if not self.eval_mode:
            p = p.clone()
            p[:, 2] += (~role) * self.cfg.reset_height_offset

        quaternion_wxyz = mat_to_quat(rotation)
        root_pose = torch.cat((p + origins, quaternion_wxyz[:, 1:4], quaternion_wxyz[:, 0:1]), dim=-1)
        root_com_b = getattr(self, "_root_com_pos_b", None)
        if root_com_b is None:
            root_com_b = self.robot.data.body_com_pos_b.torch[:, 0].detach().clone()
            self._root_com_pos_b = root_com_b
        v_com = velocity + torch.linalg.cross(angular_velocity, rotate_vec(rotation, root_com_b), dim=-1)
        root_com_vel = torch.cat((v_com, angular_velocity), dim=-1)
        inv = self._inv_joint_ids
        joint_pos_sim = joint_pos[:, inv].contiguous()
        joint_vel_sim = joint_vel[:, inv].contiguous()
        target_sim = (self.default_q + self.xi[:, self.layout.calibration])[:, inv].contiguous()

        mask_wp = wp.from_torch(reset_mask, dtype=wp.bool)
        self.robot.write_root_link_pose_to_sim_mask(root_pose=root_pose, env_mask=mask_wp)
        self.robot.write_root_com_velocity_to_sim_mask(root_velocity=root_com_vel, env_mask=mask_wp)
        self.robot.write_joint_state_to_sim_mask(position=joint_pos_sim, velocity=joint_vel_sim, env_mask=mask_wp)
        self.robot.set_joint_position_target_mask(target=target_sim, env_mask=mask_wp)

        self.recovery_role.copy_(torch.where(reset_mask, role, self.recovery_role))
        self.time_steps.copy_(torch.where(reset_mask, frames, self.time_steps))
        self.start_bin.copy_(torch.where(reset_mask, bins, self.start_bin))
        self.ep_ret.copy_(torch.where(reset_mask, 0.0, self.ep_ret))
        self.sampler.reset_masked(reset_mask, frames)
        self.metrics["sample_bin"].copy_(torch.where(reset_mask, bins.float(), self.metrics["sample_bin"]))

    @torch.no_grad()
    def record_step_graph_safe(
        self,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        tracking_reward: torch.Tensor,
    ) -> None:
        lengths = self._env.episode_length_buf.float()
        self.ep_ret.add_(reward)
        done = terminated | truncated
        done_f = done.float()
        max_step_reward = self.mdp.max_step_reward
        self._graph_ep_len_sum.add_((lengths * done_f).sum())
        safe_len = lengths.clamp_min(1.0)
        self._graph_ep_ret_norm_sum.add_(((self.ep_ret / (safe_len * max_step_reward)) * done_f).sum())
        self._graph_ep_done_count.add_(done_f.sum())
        self.sampler.record_step_no_update(
            self.time_steps,
            (tracking_reward / max_step_reward).clamp(0.0, 1.0),
            terminated,
            truncated,
        )

    def drain_graph_episode_metrics(self) -> dict[str, torch.Tensor]:
        count = self._graph_ep_done_count.item()
        if count <= 0:
            return {}
        out = {
            "ep_len": (self._graph_ep_len_sum / count).detach(),
            "ep_ret_norm": (self._graph_ep_ret_norm_sum / count).detach(),
        }
        self._graph_ep_len_sum.zero_()
        self._graph_ep_ret_norm_sum.zero_()
        self._graph_ep_done_count.zero_()
        return out

    def record_step(
        self,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
        tracking_reward: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Record one post-physics reward before autoreset, on every rank.

        The manager has already incremented ``episode_length_buf``. This method
        does not advance reference frames or reset episodes; ``compute`` and
        ``reset`` perform those operations after terminal transitions are saved.
        Curriculum terms must only read these statistics, never update them.
        """
        lengths = self._env.episode_length_buf.float()
        self.ep_ret.add_(reward)
        self.last_episode_metrics = {}
        if self.eval_mode:
            return self.last_episode_metrics

        reset_ids = (terminated | truncated).nonzero(as_tuple=False).squeeze(-1)
        episode_lengths = lengths[reset_ids]
        if reset_ids.numel() > 0:
            max_step_reward = self.mdp.max_step_reward
            self.last_episode_metrics = {
                "ep_len": episode_lengths,
                "ep_ret_norm": self.ep_ret[reset_ids] / (episode_lengths * max_step_reward),
            }

        max_step_reward = self.mdp.max_step_reward
        self.sampler.record_step(
            self.time_steps,
            (tracking_reward / max_step_reward).clamp(0.0, 1.0),
            terminated,
            truncated,
            **({"active_mask": ~self.plan_controller.enabled} if self.plan_controller is not None else {}),
        )
        return self.last_episode_metrics


@configclass
class SuperMimicMotionCommandCfg(CommandTermCfg):
    class_type: type = SuperMimicMotionCommand
    asset_name: str = "robot"
    # The environment wrapper resolves these when runtime objects are omitted.
    motion_paths: list[str] = []
    motion_file: str | None = None
    urdf_path: str | None = None
    step_dt: float = DEFAULT_MDP_CFG.timing.control_dt
    gamma: float = 0.99
    goal_frames: int = 10
    eval_mode: bool = False
    reset_noise: bool = True
    reset_noise_cfg: ResetNoiseCfg = ResetNoiseCfg()
    reset_height_offset: float = 0.20
    recovery_enabled: bool = False
    # resampling_time_range is required by CommandTermCfg; SuperMimicMotionCommand
    # uses mastery-weighted sampling rather than fixed resampling intervals, so we set
    # a large range and ignore it in _resample_command (the base class never fires
    # forced resampling inside an episode when the range is long).
    resampling_time_range: tuple[float, float] = (1e9, 1e9)


def canonical_state(env) -> tuple[torch.Tensor, ...]:
    """Return ``(p, R, v, w, q, qd)`` in the motion frame."""

    command = env.command_manager.get_term("motion")
    robot = command.robot
    pose = robot.data.root_link_pose_w.torch.clone()
    position = pose[:, :3] - env.scene.env_origins
    quaternion_xyzw = pose[:, 3:7]
    rotation = quat_to_mat(torch.cat((quaternion_xyzw[:, 3:4], quaternion_xyzw[:, :3]), dim=-1))
    if getattr(env.cfg, "backend", None) == "newton" and hasattr(robot.data, "root_com_vel_w"):
        root_com_b = getattr(command, "_root_com_pos_b", None)
        if root_com_b is None:
            root_com_b = robot.data.body_com_pos_b.torch[:, 0].detach().clone()
            command._root_com_pos_b = root_com_b
        com_vel = robot.data.root_com_vel_w.torch
        w = com_vel[:, 3:6].clone()
        v = com_vel[:, :3] - torch.linalg.cross(w, rotate_vec(rotation, root_com_b), dim=-1)
    else:
        velocity = robot.data.root_link_vel_w.torch.clone()
        v, w = velocity[:, :3], velocity[:, 3:6]
    joint_pos = robot.data.joint_pos.torch[:, command.joint_ids].clone()
    joint_vel = robot.data.joint_vel.torch[:, command.joint_ids].clone()
    return position, rotation, v, w, joint_pos, joint_vel


__all__ = ["SuperMimicMotionCommand", "SuperMimicMotionCommandCfg", "canonical_state"]
