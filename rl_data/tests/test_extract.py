"""Offline tests on synthetic rows. They exercise extraction logic only; they say nothing about the
real Nemotron schemas (use `inspect` for that)."""
import pytest

from nemotron_prep.classify import classify
from nemotron_prep.config import load_config_dict
from nemotron_prep.extract import extract_preference, extract_rl, extract_sft
from nemotron_prep.utils import Reject
from nemotron_prep.validate import validate_record


def cfg_for(*sources):
    return load_config_dict({"sources": list(sources)})


def src(cfg, i=0):
    return cfg["sources"][i]


def test_sft_multi_turn_keeps_only_last_user_when_standalone():
    cfg = cfg_for({"name": "s", "hf_id": "x/y", "role": "sft", "domain_hint": "mathematics"})
    row = {"messages": [{"role": "user", "content": "What is 2+2?"},
                        {"role": "assistant", "content": "4"},
                        {"role": "user", "content": "Prove that the sum of two even integers is even, in full detail."},
                        {"role": "assistant", "content": "Let a=2m and b=2n. Then a+b=2(m+n)."}]}
    out = extract_sft(row, src(cfg), cfg["extraction"])
    assert [m["role"] for m in out["prompt_msgs"]] == ["user"]
    assert out["prompt_msgs"][0]["content"].startswith("Prove")


def test_sft_short_referential_followup_keeps_context():
    cfg = cfg_for({"name": "s", "hf_id": "x/y", "role": "sft", "domain_hint": "general_coding"})
    row = {"messages": [{"role": "user", "content": "Write a python function to reverse a string."},
                        {"role": "assistant", "content": "def rev(s): return s[::-1]"},
                        {"role": "user", "content": "Now add type hints"},
                        {"role": "assistant", "content": "def rev(s: str) -> str: return s[::-1]"}]}
    out = extract_sft(row, src(cfg), cfg["extraction"])
    assert len(out["prompt_msgs"]) == 3 and out["ctx_info"]["context_expanded"]


def test_sft_tool_trajectory_rejected():
    cfg = cfg_for({"name": "s", "hf_id": "x/y", "role": "sft", "domain_hint": "general_coding"})
    row = {"messages": [{"role": "user", "content": "run ls"}, {"role": "assistant", "content": "", "tool_calls": [{"x": 1}]},
                        {"role": "tool", "content": "a b"}, {"role": "assistant", "content": "done"}]}
    with pytest.raises(Reject) as e:
        extract_sft(row, src(cfg), cfg["extraction"])
    assert e.value.reason == "tool_use_trajectory"


def pref_cfg():
    return cfg_for({"name": "g", "hf_id": "x/g", "role": "preference"})


def test_pairwise_label_sign_convention():
    cfg = pref_cfg()
    row = {"context": [{"role": "user", "content": "Explain recursion in detail please."}],
           "response1": "A long and helpful answer about recursion.", "response2": "idk", "overall_preference": -2}
    p = extract_preference(row, src(cfg), cfg["extraction"])[0]
    assert p["chosen"].startswith("A long") and p["rejected"] == "idk"


def test_pairwise_tie_is_not_a_pair():
    cfg = pref_cfg()
    row = {"context": [{"role": "user", "content": "Explain recursion in detail please."}],
           "response1": "aaa", "response2": "bbb", "overall_preference": 0}
    with pytest.raises(Reject) as e:
        extract_preference(row, src(cfg), cfg["extraction"])
    assert e.value.reason == "preference_tie"


def test_judge_prompt_is_never_turned_into_a_pair():
    cfg = pref_cfg()
    row = {"messages": [{"role": "user", "content": "You are an impartial judge. [The Start of Assistant A's Response] hi [The End]"},
                        {"role": "assistant", "content": "A is better"}]}
    with pytest.raises(Reject) as e:
        extract_preference(row, src(cfg), cfg["extraction"])
    assert e.value.reason == "genrm_judge_training_prompt"


def test_ranked_candidates_best_vs_worst():
    cfg = pref_cfg()
    row = {"prompt": "Write a haiku about code, please.",
           "responses": [{"text": "mid", "score": 2}, {"text": "best", "score": 5}, {"text": "worst", "score": 1}]}
    p = extract_preference(row, src(cfg), cfg["extraction"])[0]
    assert (p["chosen"], p["rejected"]) == ("best", "worst")


def rl_cfg(vt, **kw):
    return cfg_for({"name": "r", "hf_id": "x/r", "role": "rl", "verifier_type": vt, "domain_hint": "mathematics", **kw})


def test_rl_math_preserves_answer_and_extras():
    cfg = rl_cfg("math_answer")
    row = {"uuid": "u1", "responses_create_params": {"input": [{"role": "user", "content": "Solve x+1=2. Put answer in \\boxed{}."}],
                                                   "temperature": 1, "top_p": 1},
           "expected_answer": "1", "agent_ref": {"name": "math_with_judge_simple_agent"}}
    out = extract_rl(row, src(cfg), cfg["extraction"], "uuid", None)
    vm = out["verifier_metadata"]
    assert vm["expected_answer"] == "1" and vm["answer_format"] == "boxed"
    assert vm["extra_fields"]["agent_ref"]["name"] == "math_with_judge_simple_agent"
    assert vm["extra_fields"]["responses_create_params"] == {"temperature": 1, "top_p": 1}


def test_rl_empty_prompt_with_placeholder_is_rejected_not_dropped_silently():
    cfg = rl_cfg("math_answer")
    row = {"responses_create_params": {"input": [{"role": "user", "content": ""}]}, "expected_answer": "1",
           "_hf_placeholder": {"mode": "exact", "dataset": "a/b", "split": "train", "row": 3}}
    with pytest.raises(Reject) as e:
        extract_rl(row, src(cfg), cfg["extraction"], None, None)
    assert e.value.reason == "unresolved_hf_placeholder"


def test_rl_coding_tests_kept_and_length_checked():
    cfg = cfg_for({"name": "c", "hf_id": "x/c", "role": "rl", "verifier_type": "unit_tests", "domain_hint": "competitive_programming"})
    ok = {"question": "Read n and print n squared.", "verifier_metadata": {"unit_tests": {"inputs": ["2\n", "3\n"], "outputs": ["4\n", "9\n"]}}}
    out = extract_rl(ok, src(cfg), cfg["extraction"], None, None)
    assert out["verifier_metadata"]["num_tests"] == 2 and out["verifier_metadata"]["tests_format"] == "stdio_io_lists"
    bad = {"question": "Read n and print n squared.", "verifier_metadata": {"unit_tests": {"inputs": ["2\n"], "outputs": []}}}
    with pytest.raises(Reject):
        extract_rl(bad, src(cfg), cfg["extraction"], None, None)


def test_sft_cannot_validate_as_grpo():
    rec = {"prompt": "write a CUDA kernel", "domain": "cuda_programming", "subdomain": "general", "verifier_type": "unit_tests",
           "verifier_metadata": {"tests": [1]}, "source": "x", "license": "l",
           "provenance": {"source_dataset": "x", "source_role": "sft"}}
    assert "grpo_from_non_rl_source" in validate_record("grpo", rec)


def test_classifier_cuda_override_and_auto():
    cfg = cfg_for({"name": "o", "hf_id": "x/o", "role": "sft", "domain_hint": "general_coding"})
    cls = classify("Write a CUDA kernel using __global__ and threadIdx", "__global__ void k(){ int i=threadIdx.x; }", src(cfg), {})
    assert cls.domain == "cuda_programming" and cls.method == "cuda_override"
    auto = cfg_for({"name": "a", "hf_id": "x/a", "role": "preference"})
    assert classify("Tell me a joke about cats", "ok", src(auto), {}).domain is None


def test_standalone_prompt_with_generic_words_is_not_referential():
    cfg = cfg_for({"name": "s", "hf_id": "x/y", "role": "sft", "domain_hint": "general_coding"})
    row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"},
                        {"role": "user", "content": "Now write a function that checks if it is a palindrome."},
                        {"role": "assistant", "content": "def p(s): return s == s[::-1]"}]}
    out = extract_sft(row, src(cfg), cfg["extraction"])
    assert len(out["prompt_msgs"]) == 1
    row["messages"][2]["content"] = "Fix the error in the code above, it still fails on empty input."
    out = extract_sft(row, src(cfg), cfg["extraction"])
    assert out["ctx_info"]["context_expanded"]


@pytest.mark.parametrize("raw,clean,kind", [
    ("42", "42", "numeric"), (" -3.5 ", "-3.5", "numeric"), ("$\\frac{3}{4}$", "\\frac{3}{4}", "numeric"),
    ("1,000", "1,000", "numeric"), ("\\(2\\sqrt{3}\\)", "2\\sqrt{3}", "expression"), ("\\[x^2+1\\]\r\n", "x^2+1", "expression"),
    ("$$\\pi/2$$", "\\pi/2", "expression"), ("(B)", "(B)", "choice"), ("C", "C", "choice"),
    ("\\{1, 2, 3\\}", "\\{1, 2, 3\\}", "set"), ("1, 2, 5", "1, 2, 5", "set"), ("[0, 1)", "[0, 1)", "set"),
    ("No solution exists", "No solution exists", "free_text"), ("Yes", "Yes", "free_text"),
])
def test_expected_answer_clean_and_kind(raw, clean, kind):
    from nemotron_prep.extract import describe_answer
    d = describe_answer(raw)
    assert (d["expected_answer_clean"], d["expected_answer_kind"]) == (clean, kind)


def test_rl_math_keeps_raw_answer_and_adds_clean():
    cfg = rl_cfg("math_answer")
    row = {"question": "Solve x^2 = 4 for positive x, please.", "expected_answer": "$2$\r\n"}
    vm = extract_rl(row, src(cfg), cfg["extraction"], None, None)["verifier_metadata"]
    assert vm["expected_answer"] == "$2$\r\n"
    assert vm["expected_answer_clean"] == "2" and vm["expected_answer_kind"] == "numeric"
