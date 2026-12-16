"""RL-Math-v2 `_hf_question_placeholder` rows (DAPO-Math-17k / Skywork-OR1-RL-Data references)."""
import glob
import json

import pytest

from nemotron_prep.config import load_config_dict
from nemotron_prep.extract import PlaceholderResolver, external_fields, extract_rl
from nemotron_prep.utils import Reject

from conftest import read_jsonl

SRC = {"name": "rl_math_v2", "hf_id": "nvidia/Nemotron-RL-Math-v2", "role": "rl",
       "verifier_type": "math_answer", "domain_hint": "mathematics"}


def placeholder_row(expected_answer="", **ph_extra):
    """Shape copied from a real RL-Math-v2 row (revision bef4ee9a)."""
    ph = {"mode": "exact", "dataset": "BytedTsinghua-SIA/DAPO-Math-17k", "split": "train", "row": 2,
          "prefix": "Solve this problem. Enclose your final answer in \\boxed{}.\n\n", "suffix": "", **ph_extra}
    return {"question": "", "expected_answer": expected_answer,
            "responses_create_params": {"input": [{"role": "user", "content": ""}], "temperature": 1.0, "top_p": 1.0},
            "verifier_type": "math_with_judge", "agent_ref": {"type": "responses_api_agents", "name": "math_with_judge_simple_agent"},
            "uuid": "bd1eff54-9e2e-4218-94f5-62c2410bd593", "_hf_question_placeholder": ph}


def fake_resolver(table=None):
    table = table or {2: ("How many positive divisors does 36 have?", "9")}
    meta = {"revision": "fake", "license": "apache-2.0", "license_flags": []}
    return PlaceholderResolver(loader=lambda d, s: (table, meta))


def cfg(resolve=True, **src_extra):
    return load_config_dict({"extraction": {"resolve_hf_placeholders": resolve}, "sources": [{**SRC, **src_extra}]})


# ------------------------------------------------------------------ extraction level
def test_default_candidates_find_hf_question_placeholder():
    c = cfg(resolve=False)
    assert c["sources"][0]["fields"]["placeholder"][0] == "_hf_question_placeholder"
    with pytest.raises(Reject) as e:
        extract_rl(placeholder_row(), c["sources"][0], c["extraction"], "uuid", None)
    assert e.value.reason == "unresolved_hf_placeholder"


def test_placeholder_row_with_question_text_still_takes_placeholder_branch():
    """Even if `question` is non-empty, an empty user turn + placeholder must use the placeholder."""
    c = cfg()
    row = placeholder_row()
    row["question"] = "stale text that must not be used"
    out = extract_rl(row, c["sources"][0], c["extraction"], "uuid", fake_resolver())
    assert out["prompt_source"] == "hf_placeholder_resolved"
    assert "stale" not in out["prompt_msgs"][0]["content"]


def test_resolved_prompt_and_external_answer():
    c = cfg()
    out = extract_rl(placeholder_row(), c["sources"][0], c["extraction"], "uuid", fake_resolver())
    p = out["prompt_msgs"][0]["content"]
    assert p == "Solve this problem. Enclose your final answer in \\boxed{}.\n\nHow many positive divisors does 36 have?"
    vm = out["verifier_metadata"]
    assert vm["expected_answer"] == "9" and out["answer_source"] == "external_placeholder"
    assert vm["expected_answer_kind"] == "numeric"
    assert "_hf_question_placeholder" not in vm["extra_fields"]


def test_rows_own_answer_wins_over_external():
    c = cfg()
    out = extract_rl(placeholder_row(expected_answer="10"), c["sources"][0], c["extraction"], "uuid", fake_resolver())
    assert out["verifier_metadata"]["expected_answer"] == "10" and out["answer_source"] == "row"


def test_no_answer_anywhere_is_no_expected_answer():
    c = cfg()
    r = fake_resolver({2: ("How many positive divisors does 36 have?", None)})
    with pytest.raises(Reject) as e:
        extract_rl(placeholder_row(), c["sources"][0], c["extraction"], "uuid", r)
    assert e.value.reason == "no_expected_answer"


def test_canonical_mode_uses_lead_and_trail():
    """Real row 33 of RL-Math-v2 uses mode 'canonical' with lead/trail (see fill_placeholders.py)."""
    r = fake_resolver({0: ("Find x if 2x = 6.", "3")})
    ph = {"mode": "canonical", "dataset": "d", "split": "train", "row": 0,
          "lead": "Please solve this math problem. Put your final answer inside \\boxed{}.\n\n", "trail": "",
          "prefix": "IGNORED ", "suffix": " IGNORED"}
    text, ans = r.resolve(ph)
    assert text == "Please solve this math problem. Put your final answer inside \\boxed{}.\n\nFind x if 2x = 6." and ans == "3"
    text, _ = r.resolve({**ph, "mode": "exact"})
    assert text == "IGNORED Find x if 2x = 6. IGNORED"
    with pytest.raises(Reject) as e:
        r.resolve({**ph, "mode": "fuzzy"})
    assert e.value.reason == "placeholder_mode_unsupported"


def test_no_double_boxed_wrapper():
    r = fake_resolver({0: ("Find x. Put the answer in \\boxed{}.", "3")})
    text, ans = r.resolve({"mode": "exact", "dataset": "d", "row": 0,
                           "prefix": "Enclose in \\boxed{}. ", "suffix": " Use \\boxed{}."})
    assert text == "Find x. Put the answer in \\boxed{}." and ans == "3"
    assert r.last_info["wrapper_skipped"] == ["prefix", "suffix"]


def test_strip_patterns_from_config_remove_dapo_instructions():
    import yaml
    with open("configs/default.yaml", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    src = next(s for s in raw["sources"] if s["name"] == "rl_math_v2")
    assert raw["extraction"]["resolve_hf_placeholders"] is True
    dapo = ("Solve the following math problem step by step. The last line of your response should be of the form "
            "Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\nWhat is 6*7?\n\n"
            "Remember to put your answer on its own line after \"Answer:\".")
    r = fake_resolver({0: (dapo, "42")})
    text, _ = r.resolve({"dataset": "d", "row": 0, "prefix": "P: "}, src["placeholder_strip_patterns"])
    assert text == "P: What is 6*7?"


def test_external_fields_dapo_and_skywork_shapes():
    dapo = {"prompt": [{"content": "Q1", "role": "user"}], "reward_model": {"ground_truth": "34", "style": "x"}}
    sky = {"prompt": [{"content": "Q2", "role": "user"}], "reward_model": {"ground_truth": "[\"15625\"]", "style": "rule"}}
    assert external_fields(dapo) == ("Q1", "34")
    assert external_fields(sky) == ("Q2", "15625")
    multi = {"prompt": [{"content": "Q6", "role": "user"}], "reward_model": {"ground_truth": "[\"a\", \"b\"]"}}
    assert external_fields(multi) == ("Q6", "a")          # first element, like fill_placeholders.py
    # fallback order: answer, final_answer, solution
    assert external_fields({"problem": "Q3", "final_answer": "f", "solution": "s"}) == ("Q3", "f")
    assert external_fields({"problem": "Q4", "solution": "s"}) == ("Q4", "s")
    assert external_fields({"problem": "Q5"}) == ("Q5", None)


def test_external_dataset_loaded_once_and_failures_cached():
    calls = []

    def loader(d, s):
        calls.append((d, s))
        return {i: (f"q{i}", str(i)) for i in range(5)}, {"license": "mit"}

    r = PlaceholderResolver(loader=loader)
    for i in range(5):
        r.resolve({"dataset": "d", "split": "train", "row": i})
    assert calls == [("d", "train")] and r.datasets["d"]["rows_resolved"] == 5

    def broken(d, s):
        calls.append("broken")
        raise ConnectionError("down")

    r2 = PlaceholderResolver(loader=broken)
    for _ in range(3):
        with pytest.raises(Reject) as e:
            r2.resolve({"dataset": "d", "row": 0})
        assert e.value.reason == "placeholder_dataset_unavailable"
    assert calls.count("broken") == 1


# ------------------------------------------------------------------ pipeline level
def test_pipeline_resolves_placeholder_into_grpo_record(run_pipeline):
    p, out = run_pipeline([SRC], {"rl_math_v2": [placeholder_row()]},
                          extraction={"resolve_hf_placeholders": True}, resolver=fake_resolver())
    recs = read_jsonl(glob.glob(str(out / "grpo" / "mathematics" / "part-*.jsonl"))[0])
    assert len(recs) == 1
    rec = recs[0]
    assert "36" in rec["prompt"] and rec["verifier_metadata"]["expected_answer"] == "9"
    assert rec["provenance"]["answer_source"] == "external_placeholder"
    assert rec["provenance"]["needs_manual_check"] is True
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["external_placeholder_datasets"]["BytedTsinghua-SIA/DAPO-Math-17k"]["license"] == "apache-2.0"


def test_pipeline_unresolved_placeholder_is_quarantined(run_pipeline):
    p, out = run_pipeline([SRC], {"rl_math_v2": [placeholder_row()]}, extraction={"resolve_hf_placeholders": False})
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["rejections"] == {"rl_math_v2|grpo|unresolved_hf_placeholder": 1}
    q = read_jsonl(out / "quarantine" / "rl_math_v2" / "unresolved_hf_placeholder.jsonl")
    assert len(q) == 1 and q[0]["raw"]["_hf_question_placeholder"]["row"] == 2
