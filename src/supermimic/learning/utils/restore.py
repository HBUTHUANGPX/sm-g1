"""Nonmutating structural checks for a SuperMimic training snapshot."""

import math
import operator
import random
from collections.abc import Mapping

import torch


def counter(value, name):
    try:
        number = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"Invalid integer checkpoint counter {name}") from exc
    if isinstance(value, bool) or not 0 <= number <= torch.iinfo(torch.int64).max:
        raise ValueError(f"Invalid checkpoint counter {name}")
    return number


def check_tensor(value, expected, name):
    if (
        not isinstance(value, torch.Tensor)
        or value.shape != expected.shape
        or value.layout != torch.strided
        or value.is_quantized
        or value.device.type == "meta"
    ):
        raise ValueError(f"Incompatible checkpoint tensor {name}")


def check_module(module, state, name):
    expected = module.state_dict()
    if not isinstance(state, Mapping) or state.keys() != expected.keys():
        raise ValueError(f"Missing or unexpected {name} state keys")
    for key, tensor in expected.items():
        check_tensor(state[key], tensor, f"{name}.{key}")


def check_optimizer(optimizer, snapshot, name):
    if hasattr(optimizer, "muon") and hasattr(optimizer, "adam"):
        if optimizer.muon is not None:
            check_optimizer(optimizer.muon, snapshot["muon"], f"{name}.muon")
        check_optimizer(optimizer.adam, snapshot["adam"], f"{name}.adam")
        return
    groups, states = snapshot["param_groups"], snapshot["state"]
    if not isinstance(states, Mapping) or len(groups) != len(optimizer.param_groups):
        raise ValueError(f"Incompatible {name} optimizer groups")
    parameters = {}
    for group, current in zip(groups, optimizer.param_groups, strict=True):
        ids = group["params"]
        if len(ids) != len(current["params"]):
            raise ValueError(f"Incompatible {name} optimizer parameter count")
        if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
            lr, eps, decay = (float(group[key]) for key in ("lr", "eps", "weight_decay"))
            betas = group["betas"]
            if (
                not all(math.isfinite(v) and v >= 0 for v in (lr, eps, decay))
                or len(betas) != 2
                or not all(0 <= float(beta) < 1 for beta in betas)
                or not isinstance(group["amsgrad"], bool)
            ):
                raise ValueError(f"Invalid {name} Adam group")
        for identifier, param in zip(ids, current["params"], strict=True):
            if identifier in parameters:
                raise ValueError(f"Duplicate {name} parameter id")
            parameters[identifier] = param
            if identifier not in states or not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
                continue
            row = states[identifier]
            if not isinstance(row, Mapping):
                raise ValueError(f"Invalid {name} Adam state")
            if not row:
                continue
            step = row["step"]
            if isinstance(step, torch.Tensor) and (step.numel() != 1 or step.device.type == "meta"):
                raise ValueError(f"Invalid {name} Adam step")
            if not math.isfinite(float(step)) or float(step) < 0:
                raise ValueError(f"Invalid {name} Adam step")
            keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if group["amsgrad"] else ("exp_avg", "exp_avg_sq")
            for key in keys:
                check_tensor(row[key], param, f"{name}.{key}")
    if states.keys() - parameters.keys():
        raise ValueError(f"Unknown {name} optimizer parameter id")


def cuda_rng_state(state, device):
    """Select canonical per-device state only when the restore device is known."""
    states = state.get("cuda_by_device")
    if states is None:
        return state.get("cuda")
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index >= len(states):
        raise ValueError(f"Checkpoint CUDA RNG device cuda:{index} is unavailable")
    return states[index]


def check_rng(snapshot, device, rank=None):
    """Validate with disposable generators; leave process and device RNG unchanged."""
    states = snapshot.get("rng_by_rank") if rank is not None else None
    if states is not None and not isinstance(states, (list, tuple)):
        raise ValueError("Invalid rng_by_rank")
    state = snapshot.get("rng")
    if states:
        state = states[rank] if rank < len(states) else states[0]
    if not state:
        return
    if not isinstance(state, Mapping):
        raise ValueError("Invalid checkpoint RNG mapping")
    cpu = state["torch"]
    if not isinstance(cpu, torch.Tensor) or cpu.device.type == "meta":
        raise ValueError("Invalid CPU RNG state")
    torch.Generator(device="cpu").set_state(cpu.cpu())
    if "python" in state and (rank is None or state["python"] is not None):
        random.Random(0).setstate(state["python"])
    if device.type == "cuda":
        cuda = cuda_rng_state(state, device)
        if cuda is not None:
            torch.Generator(device=device).set_state(cuda.cpu())
