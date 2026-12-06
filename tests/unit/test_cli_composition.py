"""Application composition boundaries, without constructing a simulator."""

import json

import pytest

from supermimic.cli import train
from supermimic.runtime import workflows


def test_mode_extraction_preserves_argument_precedence(tmp_path):
    config = tmp_path / "task.json"
    config.write_text(
        json.dumps(
            {
                "execution": {"mode": "check", "num_envs": 8, "log_dir": str(tmp_path)},
                "data": {"data_root": str(tmp_path)},
            }
        )
    )
    args = train.parse_arguments(["--config", str(config), "--num-envs", "3"])
    assert args.num_envs == 3 and args.mode == "check"


@pytest.mark.parametrize("failure", ["wrapper", "reset", "body", None])
def test_mode_failure_closes_owned_resources(failure):
    events = []

    class Managed:
        def close(self):
            events.append("managed.close")

    class Wrapper:
        def __init__(self, managed):
            self.managed = managed
            if failure == "wrapper":
                raise RuntimeError("wrapper")

        def reset(self):
            events.append("reset")
            if failure == "reset":
                raise RuntimeError("reset")

        def close(self):
            events.append("wrapper.close")
            self.managed.close()

    def run():
        with workflows.training_environment(Managed(), Wrapper) as env:
            env.reset()
            if failure == "body":
                raise RuntimeError("body")

    if failure:
        with pytest.raises(RuntimeError, match=failure):
            run()
    else:
        run()
    assert events.count("managed.close") == 1
    assert events.count("wrapper.close") == (failure != "wrapper")


def test_unsupported_capability_fails_before_simulator_start(tmp_path):
    # Actual unsupported CLI combinations are rejected without native imports.
    import sys

    with pytest.raises(SystemExit):
        train.parse_arguments(
            [
                "--data-root",
                str(tmp_path),
                "--log-dir",
                str(tmp_path),
                "--mode",
                "train",
                "--kinematics-execution",
                "batched",
            ]
        )
    assert "isaaclab.app" not in sys.modules
