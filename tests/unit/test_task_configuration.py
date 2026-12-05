import json

import pytest

from supermimic.cli.train import parse_arguments


def test_sections_resolve_cli_values(tmp_path):
    p = tmp_path / "task.json"
    p.write_text(
        json.dumps(
            {
                "robot": {"robot": "g1"},
                "data": {"data_root": "/private/data"},
                "task": {"recovery_enabled": False, "goal_mode": "state_relative"},
                "algorithm": {"wm_batch": 32},
                "execution": {"log_dir": "/private/out", "small_model": True, "mode": "evaluate"},
                "evaluation": {"evaluation_profile": "full_clean"},
            }
        )
    )
    args = parse_arguments(["--config", str(p)])
    assert args.recovery_enabled is False and args.small_model
    assert args.goal_mode == "state_relative" and args.wm_batch == 32


@pytest.mark.parametrize(
    "payload",
    [
        {"algorithm": {"robot": "g1"}},
        {"robot": {"unknown": 1}},
        {"unknown": {}},
        {"task": []},
        {"execution": {"small_model": "false"}},
    ],
)
def test_config_rejects_unknown_or_misplaced_fields(tmp_path, payload):
    p = tmp_path / "task.json"
    p.write_text(json.dumps(payload))
    with pytest.raises(ValueError):
        parse_arguments(["--config", str(p)])
