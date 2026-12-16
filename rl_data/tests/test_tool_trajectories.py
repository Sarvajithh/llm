"""extraction.tool_trajectories: reject | final_answer_only (OpenCode-style agentic rows)."""
import glob

import pytest
import yaml

from nemotron_prep.config import load_config_dict
from nemotron_prep.extract import extract_sft
from nemotron_prep.utils import Reject

from conftest import read_jsonl

FINAL = "Here is the kernel:\n```cuda\n__global__ void add(float* a){ a[threadIdx.x] += 1; }\n```"


def trajectory(final=FINAL, extra_tail=()):
    return {"messages": [
        {"role": "system", "content": "You are opencode."},
        {"role": "user", "content": "Write a CUDA kernel that adds one to every element of an array."},
        {"role": "assistant", "content": "Let me look at the files.", "tool_calls": [{"function": {"name": "glob"}}]},
        {"role": "tool", "content": "/testbed/include/a.h"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "write"}}]},
        {"role": "tool", "content": ""},
        {"role": "assistant", "content": final},
        *extra_tail]}


def sft_src(**kw):
    c = load_config_dict({"sources": [{"name": "oc", "hf_id": "x/oc", "role": "sft", "domain_hint": "general_coding", **kw}]})
    return c, c["sources"][0]


def test_final_answer_only_keeps_first_user_and_final_answer():
    c, s = sft_src(tool_trajectories="final_answer_only")
    out = extract_sft(trajectory(), s, c["extraction"])
    assert [m["role"] for m in out["prompt_msgs"]] == ["user"]
    assert not any(m.get("tool_calls") for m in out["prompt_msgs"])
    assert out["response"] == FINAL
    assert out["ctx_info"]["tool_turns_dropped"] == 4


def test_trajectory_ending_in_tool_call_is_rejected():
    c, s = sft_src(tool_trajectories="final_answer_only")
    row = trajectory(extra_tail=[{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash"}}]}])
    with pytest.raises(Reject) as e:
        extract_sft(row, s, c["extraction"])
    assert e.value.reason == "tool_trajectory_no_final_answer"
    row = trajectory(extra_tail=[{"role": "tool", "content": "ok"}])
    with pytest.raises(Reject) as e:
        extract_sft(row, s, c["extraction"])
    assert e.value.reason == "tool_trajectory_no_final_answer"


def test_final_answer_without_code_block_rejected_unless_disabled():
    c, s = sft_src(tool_trajectories="final_answer_only")
    with pytest.raises(Reject) as e:
        extract_sft(trajectory(final="Implementation complete in solution/solution.cu."), s, c["extraction"])
    assert e.value.reason == "tool_trajectory_no_final_answer"
    c, s = sft_src(tool_trajectories="final_answer_only", tool_trajectory_require_code_block=False)
    out = extract_sft(trajectory(final="Use async/await for readability; .then() for chaining."), s, c["extraction"])
    assert out["response"].startswith("Use async")


def test_default_mode_still_rejects_trajectories():
    c, s = sft_src()
    with pytest.raises(Reject) as e:
        extract_sft(trajectory(), s, c["extraction"])
    assert e.value.reason == "tool_use_trajectory"


def test_bad_mode_is_a_config_error():
    with pytest.raises(ValueError):
        sft_src(tool_trajectories="keep_everything")


def test_default_yaml_drops_cuda_and_sets_opencode():
    with open("configs/default.yaml", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    names = {s["name"]: s for s in raw["sources"]}
    assert "sft_cuda_v1" not in names
    assert names["sft_opencode_v1"]["tool_trajectories"] == "final_answer_only"


def test_pipeline_records_tool_turns_dropped(run_pipeline):
    src = {"name": "oc", "hf_id": "x/oc", "role": "sft", "domain_hint": "general_coding",
           "tool_trajectories": "final_answer_only"}
    p, out = run_pipeline([src], {"oc": [trajectory()]})
    recs = read_jsonl(glob.glob(str(out / "dpo_pending" / "*" / "part-*.jsonl"))[0])
    assert len(recs) == 1
    assert recs[0]["provenance"]["tool_turns_dropped"] == 4
    assert recs[0]["response"] == FINAL
