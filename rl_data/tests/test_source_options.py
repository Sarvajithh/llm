"""Per-source options: enabled, row_filters, drop_fields, response_code_fence, extraction overrides, naive mode."""
import glob
import json

import pytest

from nemotron_prep.config import load_config_dict
from nemotron_prep.extract import apply_row_filters, normalize_tests
from nemotron_prep.utils import Reject

from conftest import read_jsonl


def test_row_filters_compare_numeric_strings_and_empty():
    apply_row_filters({"average_test_score": "1.0"}, [{"field": "average_test_score", "op": "gte", "value": 1.0}])
    with pytest.raises(Reject) as e:
        apply_row_filters({"average_test_score": "0.9"}, [{"field": "average_test_score", "op": "gte", "value": 1.0}])
    assert e.value.reason == "row_filter:average_test_score"
    apply_row_filters({"filter_reason": ""}, [{"field": "filter_reason", "op": "empty"}])
    with pytest.raises(Reject):
        apply_row_filters({"filter_reason": "dup"}, [{"field": "filter_reason", "op": "empty"}])


def test_bad_row_filter_is_a_config_error():
    with pytest.raises(ValueError):
        load_config_dict({"sources": [{"name": "s", "hf_id": "x/s", "role": "sft",
                                       "row_filters": [{"field": "a", "op": "approx"}]}]})


def test_tests_format_detection_for_new_code_sources():
    pytest_mod = "from solution import f\n\ndef test_a():\n    assert f(1) == 1\n\ndef test_b():\n    assert f(2) == 2\n"
    assert normalize_tests(pytest_mod)["format"] == "pytest_module"
    assert normalize_tests(pytest_mod)["num_tests"] == 2
    asserts = json.dumps(["\nassert f(1) == 1\n", "assert f(2) == 2"])
    assert normalize_tests(asserts)["format"] == "assert_list"
    calls = json.dumps([{"type": "function_call", "fn_name": "f", "input": [1], "output": [1]}])
    assert normalize_tests(calls)["format"] == "function_call_cases"
    stdio = json.dumps([{"type": "stdin_stdout", "input": "1\n", "output": "1\n"}])
    assert normalize_tests(stdio)["format"] == "stdio_cases"


KOD = {"name": "kod", "hf_id": "x/kod", "role": "sft", "domain_hint": "general_coding", "thinking": False,
       "fields": {"prompt": ["question"], "response": ["solution"]}, "response_code_fence": "python",
       "drop_fields": ["trials"], "row_filters": [{"field": "filter_reason", "op": "empty"}]}


def kod_row(i, reason=""):
    return {"question": f"Write a function f{i} that returns the sum of a list of integers.",
            "solution": f"def f{i}(xs):\n    return sum(xs)", "filter_reason": reason, "trials": {"big": "x" * 50}}


def test_pipeline_applies_source_options(run_pipeline):
    p, out = run_pipeline([KOD], {"kod": [kod_row(0), kod_row(1, reason="near-duplicate")]})
    recs = read_jsonl(glob.glob(str(out / "dpo_pending" / "general_coding" / "part-*.jsonl"))[0])
    assert len(recs) == 1
    assert recs[0]["response"].startswith("```python\ndef f0") and recs[0]["response"].endswith("```")
    assert recs[0]["provenance"]["thinking"] is False
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["rejections"] == {"kod|dpo_pending|row_filter:filter_reason": 1}


def test_disabled_source_is_skipped_unless_named(run_pipeline, tmp_path):
    src = {**KOD, "enabled": False}
    p, out = run_pipeline([src], {"kod": [kod_row(0)]})
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["sources"] == {}
    p, out = run_pipeline([src], {"kod": [kod_row(0)]}, only=["kod"], out=tmp_path / "o2")
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["sources"]["kod"]["accepted"] == {"dpo_pending": 1}


def test_per_source_extraction_override_keeps_system_prompt():
    from nemotron_prep.extract import extract_sft
    c = load_config_dict({"sources": [{"name": "ex", "hf_id": "x/ex", "role": "sft", "domain_hint": "general_coding",
                                       "extraction": {"keep_system_prompt": True}}]})
    row = {"messages": [{"role": "system", "content": "Use SEARCH/REPLACE blocks."},
                        {"role": "user", "content": "Implement the leap year function in leap.py please."},
                        {"role": "assistant", "content": "leap.py\n<<<<<<< SEARCH\n=======\ndef leap(y): ...\n>>>>>>> REPLACE"}]}
    out = extract_sft(row, c["sources"][0], c["sources"][0]["extraction"])
    assert [m["role"] for m in out["prompt_msgs"]] == ["system", "user"]


def test_naive_mode_skips_filters_and_dedup(run_pipeline):
    src = {"name": "s", "hf_id": "x/s", "role": "sft", "domain_hint": "mathematics"}
    long_resp = "x" * 70000                            # over max_response_chars
    rows = [{"prompt": "Compute 2+2 and explain the steps.", "response": long_resp}] * 2
    p, out = run_pipeline([src], {"s": rows}, run={"naive": True})
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["sources"]["s"]["accepted"] == {"dpo_pending": 2} and rep["rejections"] == {}
