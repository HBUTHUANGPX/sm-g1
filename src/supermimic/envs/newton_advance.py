# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================


# Adapted from mujoco-warp 3.12.0 forward._advance: one limiter call added.
import warp as wp
from mujoco_warp._src import history, sleep
from mujoco_warp._src.forward import (
    _next_activation,
    _next_position,
    _next_time_builder,
    _next_velocity,
    fwd_velocity,
)
from mujoco_warp._src.types import DisableBit, EnableBit


def advance(m, d, qacc, limit_velocity):
    """Advance state and time given activation derivatives and acceleration."""
    # TODO(team): can we assume static timesteps?

    # advance activations
    wp.launch(
        _next_activation,
        dim=(d.nworld, m.nu),
        inputs=[
            m.opt.timestep,
            m.actuator_dyntype,
            m.actuator_actadr,
            m.actuator_actnum,
            m.actuator_dynprm,
            m.actuator_gainprm,
            m.actuator_biasprm,
            m.actuator_actlimited,
            m.actuator_actrange,
            d.act,
            d.act_dot,
            d.actuator_velocity,
            1.0,
            True,
        ],
        outputs=[d.act],
    )

    wp.launch(
        _next_velocity,
        dim=(d.nworld, m.nv),
        inputs=[m.opt.timestep, d.qvel, qacc, 1.0],
        outputs=[d.qvel],
    )

    # Project adaptation: constrain velocity before position integration.
    limit_velocity(m, d)
    qvel_in = d.qvel

    wp.launch(
        _next_position,
        dim=(d.nworld, m.njnt),
        inputs=[m.opt.timestep, m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, d.qpos, qvel_in, 1.0],
        outputs=[d.qpos],
    )

    # advance history buffers before time advance
    history.insert_ctrl_history(m, d)

    wp.launch(
        _next_time_builder(bool(m.opt.warn_overflow)),
        dim=d.nworld,
        inputs=[
            m.opt.timestep,
            m.is_sparse,
            d.nefc,
            d.time,
            d.efc.J_rownnz,
            d.efc.J_rowadr,
            d.nworld,
            d.naconmax,
            d.njmax,
            d.njmax_nnz,
            d.nacon,
            d.ncollision,
        ],
        outputs=[d.time, d.overflow],
    )

    wp.copy(d.qacc_warmstart, d.qacc)

    sleep_enabled = bool(m.opt.enableflags & EnableBit.SLEEP) and not bool(m.opt.disableflags & DisableBit.ISLAND)
    if sleep_enabled:
        sleep.sleep(m, d)
        fwd_velocity(m, d)
        sleep.update_sleep(m, d)
