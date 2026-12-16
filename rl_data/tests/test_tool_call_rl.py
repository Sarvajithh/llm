"""verifier_type tool_call_match (Nemotron-RL-Agentic-SWE-Pivot-v1 single-step SWE agent rows)."""
import copy
import glob
import json

import pytest
import yaml

from nemotron_prep.config import load_config_dict
from nemotron_prep.extract import extract_rl
from nemotron_prep.utils import Reject
from nemotron_prep.validate import validate_record

from conftest import read_jsonl


def swe_src():
    with open("configs/default.yaml", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    src = next(s for s in raw["sources"] if s["name"] == "rl_agentic_swe_pivot_v1")
    assert src["enabled"] is False          # out of v1 (does not fit 8 GB); the extractor still works
    return {**src, "enabled": True}


ARGS = '{"command": "cd /workspace/numpy && python -m pytest numpy/core/tests/test_x.py -q", "security_risk": "LOW"}'


def swe_row():
    """Shape copied from a real row (revision c08303ac), contents shortened."""
    return {
        "trajectory_id": 12610, "info": {"turn": 1, "step": 8, "depth": 8},
        "responses_create_params": {
            "input": [
                {"role": "system", "content": "You are OpenHands agent, a helpful AI assistant ..."},
                {"role": "user", "content": "Fix the bug in numpy where np.unique drops NaNs when axis is given."},
                {"type": "function_call", "name": "execute_bash", "arguments": '{"command": "ls"}', "call_id": "c1"},
                {"type": "function_call_output", "output": "numpy setup.py", "call_id": "c1"},
            ],
            "tools": [{"type": "function", "name": "execute_bash", "parameters": {"type": "object"}},
                      {"type": "function", "name": "str_replace_editor", "parameters": {"type": "object"}}],
            "parallel_tool_calls": True},
        "ref_patch": None,
        "ref_message": {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "execute_bash", "arguments": ARGS}}]},
        "expected_action": {"type": "function_call", "name": "execute_bash", "arguments": ARGS},
        "metadata": {"agent_cls": "codeact", "instance_id": "numpy__numpy-42c2cbe"},
        "agent_ref": {"type": "responses_api_agents", "name": "single_step_tool_use_with_argument_comparison_swe"},
        "pass_rate": 0.375, "pass_rate_total": 8, "pass_rate_passed": 3}


def cfg():
    return load_config_dict({"sources": [swe_src()]})


def test_extracts_items_verbatim_and_expected_action():
    c = cfg()
    row = swe_row()
    out = extract_rl(copy.deepcopy(row), c["sources"][0], c["extraction"], None, None)
    assert out["prompt_items"] == row["responses_create_params"]["input"]        # nothing flattened/dropped
    assert "[function_call execute_bash]" in out["prompt_text"]
    vm = out["verifier_metadata"]
    assert vm["expected_tool"] == "execute_bash" and vm["arguments_json_valid"]
    assert vm["expected_arguments"]["security_risk"] == "LOW"
    assert vm["tool_names"] == ["execute_bash", "str_replace_editor"]
    assert vm["named"]["pass_rate"] == 0.375 and vm["named"]["reference_message"]["role"] == "assistant"
    ef = vm["extra_fields"]
    assert ef["agent_ref"]["name"].startswith("single_step_tool_use") and ef["responses_create_params"] == {"parallel_tool_calls": True}
    assert out["meta"]["metadata"]["instance_id"] == "numpy__numpy-42c2cbe"


def test_expected_tool_must_be_offered():
    c = cfg()
    row = swe_row()
    row["expected_action"]["name"] = "browser"
    with pytest.raises(Reject) as e:
        extract_rl(row, c["sources"][0], c["extraction"], None, None)
    assert e.value.reason == "expected_tool_not_in_tools"


@pytest.mark.parametrize("mutate,reason", [
    (lambda r: r.pop("expected_action"), "no_expected_action"),
    (lambda r: r["responses_create_params"].pop("tools"), "no_tool_schemas"),
    (lambda r: r["responses_create_params"]["input"].pop(1), "no_user_turn"),
])
def test_missing_parts_are_rejected(mutate, reason):
    c = cfg()
    row = swe_row()
    mutate(row)
    with pytest.raises(Reject) as e:
        extract_rl(row, c["sources"][0], c["extraction"], None, None)
    assert e.value.reason == reason


def test_validator_rules_for_tool_call_match():
    base = {"prompt": [{"role": "user", "content": "x"}], "domain": "general_coding", "subdomain": "swe_agent",
            "verifier_type": "tool_call_match", "source": "s", "license": "cc-by-4.0",
            "verifier_metadata": {"expected_action": {"name": "bash"}, "tools": [{"name": "bash"}]},
            "provenance": {"source_dataset": "s", "source_role": "rl"}}
    assert validate_record("grpo", base) == []
    bad = copy.deepcopy(base)
    bad["verifier_metadata"]["expected_action"] = {}
    bad["domain"] = "mathematics"
    probs = validate_record("grpo", bad)
    assert "tool_call_without_expected_action" in probs and "tool_call_in_mathematics" in probs


def test_pipeline_writes_structured_grpo_record(run_pipeline):
    p, out = run_pipeline([swe_src()], {"rl_agentic_swe_pivot_v1": [swe_row(), swe_row()]})
    recs = read_jsonl(glob.glob(str(out / "grpo" / "general_coding" / "part-*.jsonl"))[0])
    assert len(recs) == 1                                   # second identical step is a duplicate
    r = recs[0]
    assert isinstance(r["prompt"], list) and r["prompt"][0]["role"] == "system"
    assert r["subdomain"] == "swe_agent" and r["verifier_type"] == "tool_call_match"
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["rejections"] == {"rl_agentic_swe_pivot_v1|grpo|duplicate_prompt": 1}
    assert rep["verifier_types"] == {"general_coding|tool_call_match|-": 1}


def test_long_trajectory_uses_source_filter_override(run_pipeline):
    row = swe_row()
    row["responses_create_params"]["input"].append({"type": "function_call_output", "output": "x " * 30000, "call_id": "c2"})
    p, out = run_pipeline([swe_src()], {"rl_agentic_swe_pivot_v1": [row]})
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["sources"]["rl_agentic_swe_pivot_v1"]["accepted"] == {"grpo": 1}   # > global 32K limit
