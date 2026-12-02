import json
import pytest
from mimic_baseline.tasks.supermimic.runtime.configuration import task_config_arguments

def test_sections_generate_existing_cli_arguments(tmp_path):
    p=tmp_path/"task.json"
    p.write_text(json.dumps({"robot":{"robot":"g1"}, "data":{"data_root":"/private/data"},
        "task":{"recovery_enabled":False, "goal_mode":"state_relative"},
        "algorithm":{"wm_batch":32}, "execution":{"log_dir":"/private/out","small_model":True},
        "evaluation":{"evaluation_profile":"full_clean"}}))
    args=task_config_arguments(p)
    assert "--no-recovery" in args and "--small-model" in args
    assert args[args.index("--goal-mode")+1] == "state_relative"
    assert args[args.index("--wm-batch")+1] == "32"

@pytest.mark.parametrize("payload", [
    {"algorithm":{"robot":"g1"}}, {"robot":{"unknown":1}}, {"unknown":{}},
    {"task":[]}, {"execution":{"small_model":"false"}}])
def test_config_rejects_unknown_or_misplaced_fields(tmp_path,payload):
    p=tmp_path/"task.json";p.write_text(json.dumps(payload))
    with pytest.raises(ValueError): task_config_arguments(p)
