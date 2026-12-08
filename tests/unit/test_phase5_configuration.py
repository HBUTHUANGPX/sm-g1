"""Phase 5 contracts for structured configuration and legacy ABI."""


def test_structured_config_exports_and_legacy_round_trip():
    from supermimic.learning.config import (
        ActorCfg,
        RunnerCfg,
    )
    from tests.helpers.checkpoint_fixtures import HistoricalConfig as TrainingConfig

    legacy = TrainingConfig(robot_name="g1", hist=2, goal_frames=3, recovery_enabled=True)
    restored = TrainingConfig(**legacy.as_dict())
    assert restored.as_dict() == legacy.as_dict()
    assert RunnerCfg().actor == ActorCfg()


def test_legacy_config_is_confined_to_the_checkpoint_boundary():
    import importlib
    import importlib.util

    config = importlib.import_module("supermimic.learning.config")
    assert not hasattr(config, "TrainingConfig")
    assert importlib.util.find_spec("supermimic.learning.config.legacy") is None
    assert config.RunnerCfg.__module__.endswith("config.runner")


def test_sparse_legacy_record_is_detached_and_preserves_unknown_fields():
    source = {"extra": {"x": [1, 2]}, "wm_batch": 31, "hist": 7}
    from supermimic.learning.utils.checkpoint import Checkpointer
    from supermimic.learning.utils.migrations import checkpoint_record

    runner = Checkpointer.load({"config": source, "provenance": {"small_model": True}}).runner_cfg
    assert runner.algorithm.wm_batch_size == 31
    assert runner.critic.hidden_dims == (256, 128)
    assert runner.actor.hidden_dims == runner.world_model.hidden_dims == (64, 64)
    assert list(checkpoint_record(runner).items()) == list(source.items())
    source["extra"]["x"].append(3)
    assert checkpoint_record(runner)["extra"] == {"x": [1, 2]}


def test_production_custom_run_and_checkpoint_reassembly(tmp_path, monkeypatch):
    import json

    import torch
    from test_training_cycle_parity import make_trainer

    from supermimic.cli.train import parse_arguments
    from supermimic.learning.networks.factory import build_models
    from supermimic.learning.runners.model_based_runner import (
        ModelBasedRunner,
    )
    from supermimic.runtime.configuration import resolve_run
    from supermimic.runtime.workflows import run_train

    fixture, _ = make_trainer(tmp_path)
    env, mdp = fixture.algorithm.env, fixture.algorithm.mdp
    locations = {"device": "cpu", "log_dir": str(tmp_path)}
    payload = {
        "execution": {"mode": "train", "log_dir": str(tmp_path), "small_model": True},
        "data": {"data_root": str(tmp_path)},
        "robot": {"robot": "synthetic"},
        "task": {"recovery_enabled": False, "term_height": 0.30},
        "mdp": {
            "reward": {"term_tilt": 0.70, "w_action_rate": -0.21},
            "noise": {"joint_pos": 0},
            "recovery": {"reset_probability": 0},
            "domain_randomization": {"friction": [0, 1.1]},
        },
        "actor": {
            "hidden_dims": [11],
            "z_dim": 4,
            "activation": "tanh",
            "action_limit": 0.75,
            "use_relative_orientation": False,
        },
        "algorithm": {
            "hist": 2,
            "goal_frames": 2,
            "optim": {"max_grad_norm": 0.37, "actor_betas": [0.81, 0.93]},
        },
        "replay": {"buffer_steps": 35, "warmup_steps": 16},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload))
    args = parse_arguments(["--config", str(path), "--num-envs", "2", "--iterations", "1"])
    run = resolve_run(args, locations)
    from supermimic.runtime.workflows import build_tracking_mdp

    mdp = build_tracking_mdp(run, mdp.kin, mdp.motion)
    networks = build_models(run.runner, layout=mdp.layout)
    captured = []

    original_train = ModelBasedRunner.train

    def capture(runner):
        captured.append(runner)
        original_train(runner)

    monkeypatch.setattr(ModelBasedRunner, "train", capture)
    run_train(args, run, env, mdp.motion, mdp, *networks, path, path)
    (runner,) = captured
    xi = torch.zeros(1, mdp.layout.xi_dim)
    assert runner.algorithm.normalize_xi(xi)[0, 0].item() == -1.0
    assert runner.algorithm.opt_policy.state
    assert runner.algorithm.buffer.T == 35
    assert runner.algorithm.opt_policy.param_groups[0]["betas"] == (0.81, 0.93)
    assert runner.algorithm.cfg.optim.max_grad_norm == 0.37
    assert networks[1].encoder[0].out_features == 11
    target = tmp_path / "saved.pt"
    runner.save_checkpoint(target)
    snapshot = torch.load(target, weights_only=False)
    assert snapshot["mdp"]["version"] == 1
    from supermimic.runtime.configuration import checkpoint_runtime

    assert checkpoint_runtime(snapshot, "cpu").mdp == run.mdp == mdp.mdp_cfg
    assert snapshot["learning"]["version"] == 1
    args = parse_arguments(
        [
            "--data-root",
            ".",
            "--log-dir",
            str(tmp_path),
            "--mode",
            "evaluate",
            "--robot",
            "synthetic",
            "--resume",
            str(target),
        ]
    )
    rebuilt = resolve_run(args, locations, snapshot)
    mdp = build_tracking_mdp(rebuilt, mdp.kin, mdp.motion)
    assert (mdp.cfg.term_height, mdp.cfg.term_tilt) == (0.30, 0.70)
    groups = snapshot["provenance"]["recovery"]["tracking_groups"]
    assert [g["threshold"] for g in groups.values()][:2] == [mdp.cfg.term_height, mdp.cfg.term_tilt]
    assert rebuilt.runner == run.runner
    policy = build_models(rebuilt.runner, layout=mdp.layout)[1]
    policy.load_state_dict(snapshot["policy"])
    assert isinstance(policy.encoder[1], torch.nn.Tanh)
    assert policy.action_limit == 0.75
    goal = torch.randn(2, policy.goal_dim)
    history = torch.randn(2, policy.hist, policy.obs_dim)
    assert torch.equal(networks[1](history, goal), policy(history, goal))
    from supermimic.runtime import workflows as train_cli
    from supermimic.runtime.workflows import run_evaluate

    observed = []

    def rollout(env, motion, mdp, evaluated, **kwargs):
        observed.append(evaluated(history, goal))
        assert env.action_limit == evaluated.action_limit == 0.75
        return []

    monkeypatch.setattr(train_cli, "evaluate_tracking", rollout)
    monkeypatch.setattr(train_cli, "write_results", lambda *args, **kwargs: None)
    monkeypatch.setattr(train_cli, "runtime_profile", lambda *args: {})
    run_evaluate(args, rebuilt, env, env, mdp.motion, mdp, policy, mdp.kin, snapshot)
    assert len(observed) == 1 and torch.equal(networks[1](history, goal), observed[0])
    args = parse_arguments(
        [
            "--data-root",
            ".",
            "--log-dir",
            str(tmp_path),
            "--mode",
            "train",
            "--robot",
            "synthetic",
            "--resume",
            str(target),
            "--iterations",
            "2",
        ]
    )
    resumed = resolve_run(args, locations, snapshot)
    fresh_networks = build_models(resumed.runner, layout=mdp.layout)
    from supermimic.learning.utils.checkpoint import Checkpointer

    loaded = Checkpointer.load(target)
    # A replaced/removed source must not cause a second archive read.
    target.unlink()
    run_train(args, resumed, env, mdp.motion, mdp, *fresh_networks, path, path, checkpoint=loaded)
    assert captured[-1].iteration == 2
    assert captured[-1].algorithm.optimizer_steps > runner.algorithm.optimizer_steps
    initialized_dir = tmp_path / "initialized"
    args = parse_arguments([
        "--config", str(path), "--log-dir", str(initialized_dir), "--num-envs", "2",
        "--iterations", "1", "--init-weights", str(target),
    ])
    initialized = resolve_run(
        args, dict(locations, log_dir=str(initialized_dir)), weights_checkpoint=loaded
    )
    networks = build_models(initialized.runner, layout=mdp.layout)
    run_train(args, initialized, env, mdp.motion, mdp, *networks, path, path, weights_checkpoint=loaded)
    assert captured[-1].iteration == 1
    assert captured[-1].checkpointer.provenance["weights_initialization"]["checkpoint"] == str(target.resolve())



def test_fixed_preflight_restores_saved_policy_and_rejects_unknown_version(tmp_path):
    import pytest
    import torch
    from test_evaluation_cli import fixture

    from supermimic.contracts.layouts import TaskLayout
    from supermimic.learning.networks.factory import build_policy
    from supermimic.runtime.evaluation import preflight_inputs
    from tests.helpers.checkpoint_fixtures import saved_learning

    checkpoint, data, _ = fixture(tmp_path)
    saved = torch.load(checkpoint, weights_only=False)
    saved["config"]["opaque_extension"] = {"schema": [1]}
    saved["learning"] = {
        "version": 1,
        "actor": {"hidden_dims": [9], "activation": "tanh"},
    }
    cfg = saved_learning(saved, device="cpu")
    saved["policy"] = build_policy(cfg, layout=TaskLayout(29, tuple(range(29)), 14)).state_dict()
    saved["mdp"] = {"version": 1, "domain_randomization": {"friction": [0, 2]}}
    assert len(preflight_inputs(saved, data)) == 40
    saved["learning"]["version"] = 2
    with pytest.raises(ValueError, match="version"):
        preflight_inputs(saved, data)


def test_normalized_preflight_uses_saved_actor(tmp_path):
    from test_training_cycle_parity import make_trainer

    from supermimic.learning.networks.factory import build_policy
    from supermimic.robots.synthetic.data import write_inputs
    from supermimic.runtime.evaluation import preflight_inputs
    from tests.helpers.checkpoint_fixtures import saved_learning

    fixture, _ = make_trainer(tmp_path)
    paths, urdf, usd = write_inputs(tmp_path)
    ground = tmp_path / "ground/default_ground_plane.usda"
    ground.parent.mkdir()
    ground.write_text("fixture")
    saved = fixture.checkpointer.checkpoint(0, 0)
    saved["learning"] = {
        "version": 1,
        "actor": {"hidden_dims": [9], "activation": "tanh"},
    }
    saved["policy"] = build_policy(saved_learning(saved), layout=fixture.algorithm.mdp.layout).state_dict()
    saved["mdp"] = {"version": 1, "reward": {"w_root_pos": 0}}
    assert preflight_inputs(
        saved,
        tmp_path,
        robot="synthetic",
        motion_file=paths[0],
        robot_urdf=urdf,
        robot_usd=usd,
    ) == {paths[0].stem: 50}


def test_fresh_and_legacy_newton_defaults(tmp_path):
    from supermimic.cli.train import parse_arguments
    from supermimic.runtime.configuration import resolve_run
    from tests.helpers.checkpoint_fixtures import HistoricalConfig as TrainingConfig

    locations = {"device": "cpu", "log_dir": str(tmp_path)}
    for backend in ("ovphysx", "newton"):
        args = parse_arguments(["--backend", backend, "--log-dir", str(tmp_path), "--data-root", "."])
        fresh = resolve_run(args, locations)
        assert fresh.task.newton_velocity_limits == (backend == "newton")
        legacy = TrainingConfig(robot_name="g1").as_dict()
        del (
            legacy["self_collisions"],
            legacy["newton_velocity_limits"],
            legacy["recovery_enabled"],
        )
        checkpoint = {
            "format": "supermimic-g1-v1",
            "config": legacy,
            "provenance": {"backend": backend},
        }
        restored = resolve_run(args, locations, checkpoint)
        assert restored.task.newton_velocity_limits is False
        assert restored.task.self_collisions == (backend != "newton")
        assert not restored.runner.algorithm.recovery_enabled
        assert restored.checkpoint_config().keys() == legacy.keys()


def test_invalid_native_fields_and_conflicting_checkpoint_fail_before_build(tmp_path):
    import json

    import pytest

    from supermimic.cli.train import parse_arguments
    from supermimic.runtime.configuration import resolve_run
    from tests.helpers.checkpoint_fixtures import saved_learning

    for groups in (
        {"optim": {"lr": float("nan")}},
        {"replay": {"buffer_steps": False}},
        {"actor": {"hidden_dims": [0]}},
        {"actor": {"activation": "unknown"}},
        {"algorithm": {"wm_batch": 2, "wm_batch_size": 5}},
        {"algorithm": {"hist": 0}},
    ):
        path = tmp_path / "invalid.json"
        path.write_text(json.dumps(groups))
        with pytest.raises(ValueError):
            args = parse_arguments(["--data-root", ".", "--log-dir", ".", "--config", str(path)])
            resolve_run(args, {"device": "cpu", "log_dir": "."})
    with pytest.raises(ValueError, match="Conflicting"):
        saved_learning({"config": {"lr": 0.25}, "learning": {"version": 1, "optim": {"lr": 0.5}}})


def test_fresh_default_wire_schema_matches_historical_cli(tmp_path):
    from supermimic.cli.train import parse_arguments
    from supermimic.learning.utils.migrations import (
        learning_extension,
    )
    from supermimic.runtime.configuration import resolve_run
    from tests.helpers.checkpoint_fixtures import HistoricalConfig as TrainingConfig

    args = parse_arguments(["--data-root", ".", "--log-dir", str(tmp_path)])
    run = resolve_run(args, {"device": "cpu", "log_dir": str(tmp_path)})
    expected = TrainingConfig(
        robot_name="g1",
        num_envs=64,
        iterations=10,
        eval_every=0,
        save_every=10,
        log_every=1,
        wm_batches=5,
        policy_batch=2048,
        wm_target_mode="semi_implicit",
        lr=4e-4,
        actuator_type="delayed_pd",
        recovery_enabled=True,
        newton_velocity_limits=False,
        actor_recompute="none",
        device="cpu",
        log_dir=str(tmp_path),
    ).as_dict()
    record = run.checkpoint_config()
    assert list(record.items()) == list(expected.items())
    assert learning_extension(run.runner, record, False) == {
        "version": 1,
        "world_model": {
            "hidden_dims": (1024, 1024, 1024),
            "rotation_mode": "so3",
        },
        "algorithm": {
            "policy_ema": 0.995,
            "wm_mirror": 0.5,
            "cuda_graph": True,
        },
        "optim": {
            "grad_check": "device",
            "actor_opt": "muon",
            "world_model_opt": "muon",
            "pi_lr_mult": 2.0,
            "lr_decay_ret": 0.7,
            "lr_decay_by": 1400,
            "cot_clip": 3.0,
        },
    }


def test_sparse_boundary_keeps_unknown_runtime_names_and_changed_schedule():
    from supermimic.runtime.configuration import checkpoint_runtime

    raw = {"robot_name": "g1", "data_root": {"private": "extension"}, "clip_limit": -42}
    snapshot = {"format": "supermimic-g1-v1", "config": raw}
    run = checkpoint_runtime(snapshot, "cuda:0")
    assert list(run.checkpoint_config().items()) == list(raw.items())
    run.runner.iterations = 931
    assert run.checkpoint_config() == {**raw, "iterations": 931}


def test_sectioned_algorithm_aliases_and_explicit_cli_precedence(tmp_path):
    import json

    import pytest

    from supermimic.cli.train import parse_arguments
    from supermimic.runtime.configuration import resolve_run

    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "algorithm": {
                    "action_noise": 0.21,
                    "wm_target_mode": "increment",
                    "actor_relative_orientation": False,
                    "wm_batch_size": 81,
                    "lr": 0.001,
                }
            }
        )
    )
    args = parse_arguments(["--data-root", ".", "--log-dir", ".", "--config", str(config), "--wm-batch", "15"])
    run = resolve_run(args, {"device": "cpu", "log_dir": "."})
    assert run.runner.algorithm.action_noise_std == 0.21
    assert run.runner.algorithm.wm_batch_size == 15 and run.runner.algorithm.optim.lr == 0.001
    assert run.runner.world_model.target_mode == "increment"
    assert not run.runner.actor.use_relative_orientation
    config.write_text(json.dumps({"algorithm": {"action_noise": 0.1, "action_noise_std": 0.2}}))
    with pytest.raises(ValueError, match="Duplicate"):
        parse_arguments(["--data-root", ".", "--log-dir", ".", "--config", str(config)])


def test_sparse_assets_survive_explicit_relocation():
    from supermimic.cli.train import parse_arguments
    from supermimic.runtime.configuration import checkpoint_runtime, resolve_run

    raw = {"robot_name": "g1", "opaque": [1]}
    ck = {"format": "supermimic-g1-v1", "config": raw}
    assert list(checkpoint_runtime(ck, "cuda:0").checkpoint_config().items()) == list(raw.items())
    args = parse_arguments(["--data-root", ".", "--log-dir", "."])
    assets = {"urdf": "new.urdf", "robot_usd": "new.usda", "motion_file": "new.npz"}
    run = resolve_run(args, {"device": "cpu", "log_dir": ".", **assets}, ck)
    record = run.checkpoint_config()
    assert list(record)[:2] == list(raw)
    restored = checkpoint_runtime({**ck, "config": record}, "cpu")
    assert {name: getattr(restored.data, name) for name in assets} == assets


def test_sparse_controller_uses_historical_defaults():
    from supermimic.runtime.configuration import checkpoint_runtime
    from tests.helpers.checkpoint_fixtures import HistoricalConfig as TrainingConfig

    raw = {"robot_name": "g1"}
    run = checkpoint_runtime({"format": "supermimic-g1-v1", "config": raw}, "cuda:0")
    assert run.task.actuator_type == TrainingConfig().actuator_type
    assert run.checkpoint_config() == raw


def test_direct_runner_rejects_each_invalid_setting_before_allocation(monkeypatch):
    from dataclasses import replace

    import pytest
    import torch

    from supermimic.contracts.layouts import TaskLayout
    from supermimic.learning.config import RunnerCfg
    from supermimic.learning.config.runner import validate_learning
    from supermimic.learning.networks import factory

    base = RunnerCfg(device="cpu")
    cases = [
        replace(base, actor=replace(base.actor, hidden_dims=(-1,))),
        replace(base, algorithm=replace(base.algorithm, optim=replace(base.algorithm.optim, actor_betas=(1.2, 0.9)))),
        replace(base, actor=replace(base.actor, use_relative_orientation=1)),
        replace(base, critic=replace(base.critic, layer_norm=1)),
        replace(base, replay={}),
        replace(base, seed=False),
    ]
    layout = TaskLayout(5, (3, 0), 2)
    rng = torch.get_rng_state()
    monkeypatch.setattr(factory, "WorldModel", lambda **kwargs: pytest.fail("allocated before validation"))
    monkeypatch.setattr(factory, "Policy", lambda *a, **kw: pytest.fail("allocated before validation"))
    for cfg in cases:
        for build in (
            validate_learning,
            lambda c: factory.build_models(c, layout=layout),
            lambda c: factory.build_policy(c, layout=layout),
        ):
            with pytest.raises(ValueError):
                build(cfg)
            assert torch.equal(rng, torch.get_rng_state())


def test_duplicate_orientation_aliases_in_one_json_source(tmp_path):
    import json

    import pytest

    from supermimic.cli.train import parse_arguments

    path = tmp_path / "config.json"
    for second in (False, True):
        path.write_text(
            json.dumps(
                {
                    "learning": {"algorithm": {"actor_relative_orientation": False}},
                    "actor": {"use_relative_orientation": second},
                }
            )
        )
        with pytest.raises(ValueError, match="orientation"):
            parse_arguments(["--config", str(path), "--log-dir", ".", "--data-root", "."])


def test_sparse_g1_checkpoint_uses_effective_settings_for_both_imports(tmp_path, monkeypatch):
    import pytest
    import torch
    from test_training_cycle_parity import make_trainer

    from supermimic.learning.runners.model_based_runner import ModelBasedRunner
    from supermimic.runtime.configuration import checkpoint_runtime
    from supermimic.runtime.training import training_components

    fixture, _ = make_trainer(tmp_path, robot="g1")
    saved = fixture.checkpointer.checkpoint(0, 0)
    for key in (
        "perception",
        "height_scan_size",
        "height_scan_resolution",
        "height_scan_frame",
        "recovery_enabled",
        "actor_relative_orientation",
    ):
        del saved["config"][key]
    run = checkpoint_runtime(saved, "cpu")
    alg = fixture.algorithm
    runner = ModelBasedRunner(
        *training_components(
            alg.env,
            alg.buffer,
            alg.mdp,
            alg.wm,
            alg.policy,
            alg.critic,
            alg.unflatten,
            alg.normalize_xi,
            run,
        )
    )
    path = tmp_path / "sparse.pt"
    torch.save(saved, path)
    runner.load_checkpoint(path)
    runner.checkpointer.load_weights(path)
    assert list(runner.checkpointer.checkpoint(0, 0)["config"].items()) == list(saved["config"].items())

    saved["config"]["height_scan_size"] = [1.0, 1.0]
    torch.save(saved, path)

    def unexpected_write(*args, **kwargs):
        pytest.fail("incompatible geometry reached model state installation")

    monkeypatch.setattr(runner.algorithm, "load_state_dict", unexpected_write)
    for load in (runner.load_checkpoint, runner.checkpointer.load_weights):
        with pytest.raises(ValueError, match="height_scan"):
            load(path)


def test_mdp_json_rejects_invalid_fields_and_domains(tmp_path):
    import json

    import pytest

    from supermimic.cli.train import parse_arguments

    bad = (
        {"noise": {"joint_pos": True}},
        {"reward": {"term_height": -1}},
        {"reward": {"term_height": 0}},
        {"reward": {"term_tilt": float("inf")}},
        {"noise": {"joint_vel": -1}},
        {"reward": {"body_pos_std": 0}},
        {"reward": {"soft_limit_factor": 1.1}},
        {"recovery": {"reset_probability": 1.1}},
        {"recovery": {"protection_seconds": 0.001}},
        {"recovery": {"tracking_groups": ["tilt", "height", "ankle", "wrist"]}},
        {"recovery": {"root_time_constant": 0}},
        {"domain_randomization": {"com_scale": 0}},
        {"domain_randomization": {"friction": [1, 1]}},
        {"domain_randomization": {"com_ranges": [[1, 0]] * 3}},
        {"timing": {}},
        {"noise": {"unknown": 1}},
        {"noise": []},
    )
    path = tmp_path / "mdp.json"
    payloads = [{"mdp": invalid} for invalid in bad]
    payloads.append({"task": {"term_height": 0.1}, "mdp": {"reward": {"term_height": 0.1}}})
    for payload in payloads:
        path.write_text(json.dumps(payload))
        with pytest.raises(ValueError):
            parse_arguments(["--data-root", ".", "--log-dir", ".", "--config", str(path)])


def test_mdp_preflight_and_weights_only_configuration(tmp_path):
    import random

    import pytest
    import torch
    from test_training_cycle_parity import make_trainer

    from supermimic.cli.train import parse_arguments
    from supermimic.runtime.configuration import resolve_run
    from supermimic.tasks.tracking.mdp_serialization import checkpoint_mdp

    runner, _ = make_trainer(tmp_path)
    saved = runner.checkpointer.checkpoint(7, 0)
    assert "mdp" not in saved
    assert checkpoint_mdp({"config": {"term_height": 0.3}}).reward.term_height == 0.3
    saved["mdp"] = {"version": 1, "noise": {"joint_pos": 0}}
    target = tmp_path / "weights.pt"
    torch.save(saved, target)
    args = parse_arguments(
        [
            "--robot",
            "synthetic",
            "--mode",
            "train",
            "--iterations",
            "1",
            "--data-root",
            ".",
            "--log-dir",
            ".",
            "--init-weights",
            str(target),
        ]
    )
    locations = {"device": "cpu", "log_dir": "."}
    fresh = resolve_run(args, locations, weights_checkpoint=saved)
    assert fresh.mdp.noise.joint_pos == 0 and fresh.runner.iterations == 1
    args.mdp_overrides = {"noise": {"joint_pos": 1}}
    for source in ({"weights_checkpoint": saved}, {"checkpoint": saved}):
        with pytest.raises(ValueError, match="mdp"):
            resolve_run(args, locations, **source)
    state = {name: tensor.clone() for name, tensor in runner.algorithm.policy.state_dict().items()}
    rng, python_rng = torch.get_rng_state(), random.getstate()
    for load in (runner.checkpointer.load_weights, runner.checkpointer.load_checkpoint):
        with pytest.raises(ValueError, match="mdp"):
            load(target)
        assert all(torch.equal(tensor, state[name]) for name, tensor in runner.algorithm.policy.state_dict().items())
        assert torch.equal(torch.get_rng_state(), rng) and random.getstate() == python_rng
    for extension in ({"version": True}, {"version": 2}, {"version": 1, "reward": {"term_height": 1}}):
        with pytest.raises(ValueError):
            checkpoint_mdp({"config": {"term_height": 0.2}, "mdp": extension})


def test_early_orientation_extensions_obey_flat_checkpoint_contract():
    import pytest

    from tests.helpers.checkpoint_fixtures import saved_learning

    algorithm = {"actor_relative_orientation": True}
    extension = {"version": 1, "algorithm": algorithm}
    with pytest.raises(ValueError, match="Conflicting saved learning field actor_relative_orientation"):
        saved_learning({"config": {"actor_relative_orientation": False}, "learning": extension})
    for extra in ({}, {"actor": {"use_relative_orientation": True}}):
        runner = saved_learning({"config": {}, "learning": {**extension, **extra}})
        assert runner.actor.use_relative_orientation
        assert not hasattr(runner.algorithm, "actor_relative_orientation")


def test_mdp_float32_and_step_boundaries(tmp_path, monkeypatch):
    import json

    import pytest
    import torch
    from test_training_cycle_parity import make_trainer

    from supermimic.cli.train import parse_arguments
    from supermimic.tasks.tracking.configuration import DEFAULT_MDP_CFG
    from supermimic.tasks.tracking.mdp_serialization import checkpoint_mdp

    dt = DEFAULT_MDP_CFG.timing.control_dt
    max_steps = torch.iinfo(torch.int32).max
    max_float = torch.finfo(torch.float32).max
    assert DEFAULT_MDP_CFG.recovery.protection_steps(DEFAULT_MDP_CFG.timing) == 200
    for steps in (1, max_steps):
        cfg = checkpoint_mdp(
            {
                "config": {},
                "mdp": {
                    "version": 1,
                    "recovery": {"protection_seconds": steps * dt},
                    "domain_randomization": {"friction": [0, max_float]},
                },
            }
        )
        assert cfg.recovery.protection_steps(cfg.timing) == steps
        assert cfg.domain_randomization.friction == (0, max_float)

    runner, _ = make_trainer(tmp_path)
    saved = runner.checkpointer.checkpoint(0, 0)

    def unexpected_write(*args, **kwargs):
        pytest.fail("invalid numeric domain reached state installation")

    monkeypatch.setattr(runner.algorithm, "load_state_dict", unexpected_write)
    path = tmp_path / "bad.json"
    target = tmp_path / "bad.pt"
    invalid = (
        *(
            ("recovery", "protection_seconds", seconds)
            for seconds in (dt * 0.5, (max_steps + 1) * dt, 1e8, 1e20, 1e308)
        ),
        ("domain_randomization", "friction", [0, 1e40]),
        ("domain_randomization", "friction", [0, 2**-149]),
        ("domain_randomization", "calibration_scale", max_float),
        ("domain_randomization", "com_scale", 1e-100),
        ("domain_randomization", "com_ranges", [[-max_float, max_float]] * 3),
    )
    for group, name, value in invalid:
        changes = {group: {name: value}}
        path.write_text(json.dumps({"mdp": changes}))
        with pytest.raises(ValueError, match=name):
            parse_arguments(["--data-root", ".", "--log-dir", ".", "--config", str(path)])
        saved["mdp"] = {"version": 1, **changes}
        torch.save(saved, target)
        for load in (runner.load_checkpoint, runner.checkpointer.load_weights):
            with pytest.raises(ValueError, match=name):
                load(target)
