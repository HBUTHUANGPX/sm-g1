"""Bind the learning owners to the managed environment and checkpoint contract."""

from __future__ import annotations

import torch

from supermimic.contracts.execution import robot_contract, validate_robot_contract
from supermimic.core.recovery import recovery_provenance
from supermimic.envs.control_contract import control_signature
from supermimic.learning.algorithms.supermimic import SuperMimicAlgorithm
from supermimic.learning.config import RunnerCfg
from supermimic.learning.config.runner import validate_learning
from supermimic.learning.utils.checkpoint import Checkpointer
from supermimic.learning.utils.logger import TrainingLogger
from supermimic.learning.utils.profiler import Profiler
from supermimic.runtime.safety import PeriodicCudaCache


def training_components(
    env,
    buffer,
    mdp,
    world_model,
    policy,
    critic,
    unflatten_state,
    normalize_xi,
    legacy,
    *,
    optimizers=None,
    perception=None,
    pmg=None,
    logger=None,
    profiler=None,
    provenance=None,
    distributed=None,
    physics_health=None,
    runner_cfg=None,
):
    from supermimic.runtime.configuration import RunConfig

    production = isinstance(legacy, RunConfig)
    if production:
        cfg = legacy.runner
        validate_learning(cfg)
        contract = legacy.contract_settings()
        record = legacy.checkpoint_config()
    else:
        legacy.validate()
        cfg = runner_cfg or RunnerCfg.from_legacy_config(legacy)
        if runner_cfg is not None:
            validate_learning(cfg)
        contract = legacy
        record = legacy.as_dict()
    device = torch.device(cfg.device)
    profiler = profiler or Profiler(device)
    cache = PeriodicCudaCache(device, cfg.cuda_cache_clear_interval)
    training_logger = TrainingLogger(logger, profiler, distributed, device, cache)
    managed = getattr(env, "env", env)
    model_type = SuperMimicAlgorithm
    options = {}
    if contract.perception or perception is not None or pmg is not None:
        from supermimic.learning.algorithms.supermimic_perception import PerceptionCfg, PerceptionSuperMimicAlgorithm

        model_type = PerceptionSuperMimicAlgorithm
        options.update(
            perception=perception,
            perception_cfg=PerceptionCfg.from_legacy(legacy),
            sensor_env=managed,
            pmg=pmg,
            planned_reference_env=env if pmg is not None else None,
        )
    algorithm = model_type(
        env,
        buffer,
        mdp,
        world_model,
        policy,
        critic,
        unflatten_state,
        normalize_xi,
        cfg.algorithm,
        device=device,
        logger=training_logger,
        profiler=profiler,
        cuda_cache=cache,
        distributed=distributed,
        physics_health=physics_health,
        optimizers=optimizers,
        **options,
    )
    provenance = provenance or {
        "paper": "SuperMimic, arXiv:2610.28480",
        "reference_commit": "27126bddd74381d164118ef83ee78edb58484a6b",
        "implementation": "supermimic",
        "robot": mdp.kin.spec.robot_id,
    }
    provenance["recovery"] = recovery_provenance(
        mdp.recovery_enabled,
        mdp.cfg.term_height,
        mdp.cfg.term_tilt,
        recovery_cfg=mdp.mdp_cfg.recovery,
        timing=mdp.timing,
        layout=mdp.layout,
    )

    def contract_provider():
        return robot_contract(mdp.kin.spec, mdp.layout, config=contract, control=control_signature(managed))

    def contract_validator(snapshot, *, weights_only):
        validate_robot_contract(
            snapshot,
            mdp.kin.spec,
            mdp.layout,
            config=contract,
            control=control_signature(managed),
            weights_only=weights_only,
        )

    set_action_limit = getattr(env, "set_action_limit", None)
    if set_action_limit is not None:
        set_action_limit(policy.action_limit)
    checkpointer = Checkpointer(
        algorithm,
        record,
        provenance,
        contract_provider,
        contract_validator,
        env.state_dict,
        env.load_state_dict,
        on_policy_restored=set_action_limit,
        runner_cfg=cfg if production else None,
    )
    return cfg, algorithm, training_logger, checkpointer
