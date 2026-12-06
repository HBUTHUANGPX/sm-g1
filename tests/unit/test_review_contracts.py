import copy
from types import SimpleNamespace

import pytest
import torch

from supermimic.envs.inspection.control_contract import control_signature
from supermimic.robots.registry import get_robot


def env_config():
    spec = get_robot("synthetic").specification()
    motors = {
        name: SimpleNamespace(
            joint_names_expr=[name],
            stiffness=40.0,
            damping=2.0,
            armature=0.03,
            effort_limit_sim=10.0,
            velocity_limit_sim=10.0,
            effort_limit=10.0,
            velocity_limit=10.0,
            static_friction=0.1,
            dynamic_friction=0.2,
            viscous_friction=0.3,
            min_delay=0,
            max_delay=4,
        )
        for name in spec.joint_names
    }
    return SimpleNamespace(
        mdp=SimpleNamespace(kin=SimpleNamespace(spec=spec)),
        default_q=torch.zeros(5),
        action_scale=torch.ones(4),
        cfg=SimpleNamespace(scene=SimpleNamespace(robot=SimpleNamespace(actuators=motors))),
    )


@pytest.mark.parametrize(
    "field",
    [
        "effort_limit",
        "actuator_effort_limit",
        "joint_effort_limit",
        "velocity_limit",
        "static_friction",
        "dynamic_friction",
        "viscous_friction",
        "min_delay",
        "max_delay",
    ],
)
def test_control_signature_detects_effective_parameter_change(field):
    env = env_config()
    before = control_signature(env)
    setattr(env.cfg.scene.robot.actuators["br_joint"], field, 1.0)
    assert control_signature(env) != before


def test_reference_and_grouped_controller_signature_are_equivalent():
    env = env_config()
    before = control_signature(env)
    old = env.cfg.scene.robot.actuators
    grouped = copy.deepcopy(next(iter(old.values())))
    grouped.joint_names_expr = list(old)
    for field in (
        "stiffness",
        "damping",
        "armature",
        "effort_limit_sim",
        "velocity_limit_sim",
        "effort_limit",
        "velocity_limit",
        "static_friction",
        "dynamic_friction",
        "viscous_friction",
    ):
        setattr(grouped, field, {name: getattr(a, field) for name, a in old.items()})
    env.cfg.scene.robot.actuators = {"grouped": grouped}
    assert control_signature(env) == before


def test_evaluation_input_identity_tracks_actual_normalized_bytes(tmp_path):
    from supermimic.runtime.evaluation import evaluation_input_manifest

    root = tmp_path / "data"
    root.mkdir()
    motion = root / "motion.npz"
    motion.write_bytes(b"original")
    catalog = root / "motions.yaml"
    catalog.write_text("motion_group: {test: [motion.npz]}")
    urdf = root / "robot.urdf"
    urdf.write_text("<robot/>")
    usd = root / "robot.usda"
    usd.write_text("#usda 1.0")
    kwargs = dict(robot="synthetic", motion_file=catalog, robot_urdf=urdf, robot_usd=usd)
    before = evaluation_input_manifest(root, **kwargs)
    motion.write_bytes(b"modified")
    after = evaluation_input_manifest(root, **kwargs)
    assert before != after
    assert str(catalog.resolve()) in before["files"]
    assert str(urdf.resolve()) in before["files"]


def test_full_clean_allows_only_protocol_delay_override():
    from supermimic.contracts.execution import robot_contract, validate_robot_contract
    from supermimic.contracts.layouts import TaskLayout
    from tests.helpers.checkpoint_fixtures import HistoricalConfig as TrainingConfig

    env = env_config()
    spec = env.mdp.kin.spec
    layout = TaskLayout(5, spec.action_indices, 6)
    cfg = TrainingConfig(robot_name="synthetic", actuator_type="delayed_pd")
    saved = control_signature(env)
    ck = {"robot_contract": robot_contract(spec, layout, config=cfg, control=saved)}
    actual = copy.deepcopy(saved)
    for row in actual["joint_controller_parameters"]:
        row["min_delay"] = row["max_delay"] = 0
    with pytest.raises(ValueError):
        validate_robot_contract(ck, spec, layout, config=cfg, control=actual)
    validate_robot_contract(ck, spec, layout, config=cfg, control=actual, evaluation_profile="full_clean")
    actual["action_scale"][0] *= 2
    with pytest.raises(ValueError):
        validate_robot_contract(ck, spec, layout, config=cfg, control=actual, evaluation_profile="full_clean")


def test_evaluation_rejects_same_length_input_change_during_child(tmp_path, monkeypatch):
    import json

    from test_evaluation_cli import fixture

    from supermimic.runtime import evaluation as cli

    checkpoint, data, out = fixture(tmp_path)

    def child(*args, **kwargs):
        path = data / "lafan1_g1/clip0.csv"
        path.write_text(path.read_text().replace("0.000000", "1.000000", 1))
        (out / "perclip.json").write_text(
            json.dumps(
                {"clips": [{"name": f"clip{i}", "completed": True, "normalized_return": 0.5} for i in range(40)]}
            )
        )

    monkeypatch.setattr(cli.subprocess, "run", child)
    with pytest.raises(ValueError, match="inputs changed"):
        cli.evaluate(checkpoint, data, out)
    assert (out / "failure.json").is_file()
    assert not (out / "summary.json").exists()


def test_current_controller_declares_stable_identity_and_unknown_classes_do_not():
    env = env_config()
    identity = "mimic_baseline.tasks.supermimic.envs.actuators.ResetSafeDelayedPDActuator"
    independent = type("Independent", (), {"checkpoint_identity": identity})
    grouped = type("Grouped", (), {"checkpoint_identity": identity})
    for a in env.cfg.scene.robot.actuators.values():
        a.class_type = independent
    expected = control_signature(env)
    for a in env.cfg.scene.robot.actuators.values():
        a.class_type = grouped
    assert control_signature(env) == expected
    for a in env.cfg.scene.robot.actuators.values():
        a.class_type = type("Unrelated", (grouped,), {})
    assert control_signature(env) != expected


def test_historical_grouped_alias_is_compatible_without_weakening_parameters():
    from supermimic.contracts.execution import robot_contract, validate_robot_contract
    from supermimic.contracts.layouts import TaskLayout
    from tests.helpers.checkpoint_fixtures import HistoricalConfig as TrainingConfig

    env = env_config()
    spec = env.mdp.kin.spec
    layout = TaskLayout(5, spec.action_indices, 6)
    cfg = TrainingConfig(robot_name="synthetic", newton_velocity_limits=False)
    for a in env.cfg.scene.robot.actuators.values():
        a.class_type = type("Current", (), {"checkpoint_identity": "mimic_baseline.tasks.supermimic.envs.actuators.ResetSafeDelayedPDActuator"})
    actual = control_signature(env)
    saved = copy.deepcopy(actual)
    for row in saved["joint_controller_parameters"]:
        row["controller"] = "supermimic.envs.actuators.DelayedPDActuator"
    ck = {"robot_contract": robot_contract(spec, layout, config=cfg, control=saved)}
    before = copy.deepcopy(ck)
    from supermimic.learning.utils.checkpoint import Checkpointer

    canonical = Checkpointer.load(ck)
    validate_robot_contract(canonical, spec, layout, config=cfg, control=actual)
    assert ck == before
    changed = copy.deepcopy(actual)
    changed["joint_controller_parameters"][0]["stiffness"] += 1
    with pytest.raises(ValueError, match="Control contract"):
        validate_robot_contract(canonical, spec, layout, config=cfg, control=changed)
