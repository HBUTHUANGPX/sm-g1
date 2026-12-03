"""Static host boundaries; never instantiate a context or copy Trainer state."""
from typing import Any, Callable, Protocol
import torch
from .config import TrainingConfig
from .replay import ReplayBuffer
from .networks.policy import Policy
from .networks.critic import Critic
from ..contracts.layouts import TaskLayout


class CollectionHost(Protocol):
    'Reads declared fields; writes _obs_history, global_sim_steps, global_transitions, sim_steps, transitions. Model/optimizer/cache mutations remain with Trainer-owned objects.'
    _accumulate: Callable[..., Any]
    _as_state: Callable[..., Any]
    _encode_clean_perception: Callable[..., Any]
    _encode_perception: Callable[..., Any]
    _goal: Callable[..., Any]
    _mean_tensor: Callable[..., Any]
    _obs: Callable[..., Any]
    _obs_history: torch.Tensor | None
    _relative_orientation: Callable[..., Any]
    _update_running_norms: Callable[..., Any]
    buffer: ReplayBuffer
    cfg: TrainingConfig
    cuda_cache: Any
    env: Any
    global_sim_steps: int
    global_transitions: int
    iteration: int
    mdp: Any
    normalize_xi: Callable[..., Any]
    perception: Any
    physics_health: Any
    pmg: Any
    policy: Policy
    profiler: Any
    recurrent: bool
    reference: Any
    sim_steps: int
    transitions: int
    wm: Any
    world_size: int

class WorldModelHost(Protocol):
    'Reads declared fields; writes global_windows, optimizer_steps, windows. Model/optimizer/cache mutations remain with Trainer-owned objects.'
    _as_state: Callable[..., Any]
    _average_gradients: Callable[..., Any]
    _check_physics: Callable[..., Any]
    _clip_gradient_norm: Callable[..., Any]
    _floor: torch.Tensor
    _norm_std: Callable[..., Any]
    _perception_loss_metrics: Any
    _wm_modules: Callable[..., Any]
    buffer: ReplayBuffer
    cfg: TrainingConfig
    device: torch.device
    distributed: Any
    global_windows: int
    layout: TaskLayout
    motion: Any
    normalize_xi: Callable[..., Any]
    opt_wm: Any
    optimizer_steps: int
    perception: Any
    profiler: Any
    recurrent: bool
    sampler: Any
    windows: int
    wm: Any
    world_size: int

class ActorCriticHost(Protocol):
    'Reads declared fields; writes optimizer_steps. Model/optimizer/cache mutations remain with Trainer-owned objects.'
    _as_state: Callable[..., Any]
    _average_gradients: Callable[..., Any]
    _burnin_hidden: Callable[..., Any]
    _check_physics: Callable[..., Any]
    _clean_prediction: Any
    _clip_gradient_norm: Callable[..., Any]
    _goal: Callable[..., Any]
    _obs: Callable[..., Any]
    _relative_orientation: Callable[..., Any]
    _update_running_norms: Callable[..., Any]
    buffer: ReplayBuffer
    camera: Any
    camera_geometry: Any
    cfg: TrainingConfig
    critic: Critic
    device: torch.device
    mdp: Any
    motion: Any
    normalize_xi: Callable[..., Any]
    opt_critic: Any
    opt_policy: Any
    optimizer_steps: int
    perception: Any
    policy: Any
    profiler: Any
    recurrent: bool
    reference: Any
    sampler: Any
    wm: Any
