"""Offline tests of the post-training package (no GPU, no network)."""
import dataclasses
import glob
import json
from pathlib import Path

import pytest

from src.config import load_config
from src.data import EMPTY_THINK, END, completion_text, render_prompt, sft_rows
from src.evaluation.lmeval import lm_eval_command
from src.evaluation.stats import item_scores, paired_bootstrap, pass_at_k, summarize
from src.generation.select import dpo_pairs, passrate_filter, rft_rows
from src.rewards.math import answer_region, last_boxed, math_score
from src.training.common import build_trl_config
from src.training.grpo import make_reward_funcs, order_prompts


# ------------------------------------------------------------------ configs
def test_every_arm_config_resolves():
    files = sorted(glob.glob("configs/experiments/*/[!_]*.yaml"))
    assert len(files) >= 14
    for f in files:
        c = load_config(f, seed=3)
        assert c["run_dir"].replace("\\", "/").endswith(f"{c['expert']}/{c['arm']}/s3")
        flat = json.dumps({k: v for k, v in c.items() if k != "eval"})
        assert not any(f"{{{p}}}" in flat for p in ("seed", "runs", "data", "run_dir", "expert", "arm"))


def test_chain_and_overrides(tmp_path):
    c = load_config("configs/experiments/math/P.yaml", ["model.name=Qwen/Qwen3-0.6B-Base", "dpo.beta=0.2"], seed=2)
    assert c["init_adapter"] == "runs/math/R/s2/adapter"
    assert c["model"]["name"] == "Qwen/Qwen3-0.6B-Base" and c["model"]["max_seq_length"] == 4096
    assert c["dpo"]["beta"] == 0.2 and c["lora"]["r"] == 64
    ev = load_config("configs/experiments/code/G.yaml", seed=1)["eval"]["prompts"]
    assert ev[0] == "rl_data/data/experts/code/rl_general/generation_{split}.jsonl"
    c = load_config("configs/experiments/math/R.yaml", ["paths.runs=runs/pilot"], seed=1)
    assert c["sft"]["train"] == [str(Path("runs/pilot/math/R/s1")) + "/data/rft.jsonl"]


# ------------------------------------------------------------------ rendering
class FakeTok:
    def apply_chat_template(self, msgs, tokenize, add_generation_prompt, enable_thinking=True):
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs) + "<|im_start|>assistant\n"
        return s if enable_thinking else s + EMPTY_THINK


def test_render_and_completion_formats(tmp_path):
    tok = FakeTok()
    p = render_prompt(tok, [{"role": "user", "content": "2+2?"}], thinking=False)
    assert p.endswith("<|im_start|>assistant\n" + EMPTY_THINK)
    assert completion_text("<think>\nhmm\n</think>\n\n4", thinking=False) == "4" + END
    assert completion_text("<think>\nhmm\n</think>\n\n\\boxed{4}", thinking=True).startswith("<think>")
    f = tmp_path / "train.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in [
        {"prompt": "Q1", "response": "A1", "build": {"thinking": False}},
        {"prompt": [{"role": "system", "content": "S"}, {"role": "user", "content": "Q2"}], "response": "<think>x</think>A2",
         "build": {"thinking": True}},
        {"prompt": "<|im_start|>user\nQ3<|im_end|>\n<|im_start|>assistant\n", "completion": "A3" + END}]), encoding="utf-8")
    rows = sft_rows([str(f)], tok)
    assert rows[0]["completion"] == "A1" + END and rows[0]["prompt"].endswith(EMPTY_THINK)
    assert "<|im_start|>system\nS" in rows[1]["prompt"] and rows[1]["completion"].startswith("<think>x</think>")
    assert rows[2]["completion"] == "A3" + END


# ------------------------------------------------------------------ math
@pytest.mark.parametrize("text,gold,thinking,want", [
    ("<think>long</think>\nSo \\boxed{\\frac{1}{2}}", "1/2", True, 1.0),
    ("<think>long</think>\nThe answer is \\boxed{0.5}.", "\\frac{1}{2}", True, 1.0),
    ("<think>still thinking about \\boxed{7}", "7", True, 0.0),          # truncated reasoning
    ("\\boxed{7}", "7", False, 1.0),
    ("<think>x</think>\\boxed{x^2+1}", "x^{2} + 1", True, 0.0),            # fallback is conservative on expressions
    ("<think>x</think>\\boxed{(1, 2)}", "(1,2)", True, 1.0),
])
def test_math_score_fallback(text, gold, thinking, want):
    assert math_score(text, {"type": "math_answer", "expected_answer_clean": gold}, thinking, use_math_verify=False) == want


def test_boxed_helpers():
    assert last_boxed("a \\boxed{\\frac{a}{b}} b \\boxed{{3}}") == "{3}"
    assert answer_region("<think>x", True) is None and answer_region("<think>x</think>y", True) == "y"


# ------------------------------------------------------------------ selection
def scored_row(pid, samples):
    return {"id": pid, "prompt": f"P{pid}", "verifier": {"type": "math_answer"}, "thinking": True,
            "samples": [{"text": t, "n_tokens": n, "finish_reason": fr, "score": s} for t, n, fr, s in samples],
            "pass_rate": sum(1 for *_, s in samples if s >= 1) / len(samples), "mean_score": sum(s for *_, s in samples) / len(samples)}


def test_rft_dpo_passrate_selection():
    rows = [scored_row("a", [("long right", 900, "stop", 1.0), ("short right", 100, "stop", 1.0),
                             ("wrong", 300, "stop", 0.0), ("cut", 5000, "length", 0.0)]),
            scored_row("b", [("w1", 10, "stop", 0.0), ("w2", 10, "stop", 0.0)])]
    rft = rft_rows(rows, per_prompt=1)
    assert [r["completion"] for r in rft] == ["short right" + END]
    pairs = dpo_pairs(rows, pairs_per_prompt=3, max_tokens=4096, seed=1)
    assert len(pairs) == 1 and pairs[0]["chosen"] == "short right" + END and pairs[0]["rejected"] == "wrong" + END
    kept = passrate_filter(rows, 0.125, 0.875)
    assert [r["id"] for r in kept] == ["a"] and kept[0]["pass_rate"] == 0.5


def test_dpo_pairs_partial_credit_for_code():
    row = scored_row("c", [("all", 50, "stop", 0.6), ("none", 40, "stop", 0.0), ("some", 30, "stop", 0.4)])
    pairs = dpo_pairs([row], pairs_per_prompt=2, min_margin=0.5)
    assert [(p["chosen"], p["rejected"]) for p in pairs] == [("all" + END, "none" + END)]


# ------------------------------------------------------------------ stats
def test_pass_at_k_and_summaries():
    assert pass_at_k(8, 0, 1) == 0 and pass_at_k(8, 8, 4) == 1 and abs(pass_at_k(8, 4, 1) - 0.5) < 1e-12
    a = [scored_row(str(i), [("x", 1, "stop", 0.0)] * 4) for i in range(30)]
    b = [scored_row(str(i), [("x", 1, "stop", 1.0)] * 4) for i in range(30)]
    s = summarize(b, (1, 4))
    assert s["avg"]["mean"] == 1.0 and s["pass@4"]["mean"] == 1.0 and s["n_items"] == 30
    res = paired_bootstrap(item_scores(a), item_scores(b))
    assert res["diff"] == 1.0 and res["p_two_sided"] < 0.01 and res["n_shared"] == 30


# ------------------------------------------------------------------ GRPO pieces
class StubScorer:
    def score_batch(self, texts, verifiers, thinking):
        return [1.0 if "\\boxed{4}" in t else 0.0 for t in texts]


def test_grpo_rewards_and_curriculum():
    funcs, weights = make_reward_funcs(StubScorer(), {"buffer": 10, "weight": 1.0}, max_completion_length=100)
    v = json.dumps({"type": "math_answer"})
    assert funcs[0](["p", "p"], ["\\boxed{4}", "no"], verifier_json=[v, v], thinking=[True, True]) == [1.0, 0.0]
    assert funcs[1](["p"] * 3, ["", "", ""], completion_ids=[[0] * 50, [0] * 95, [0] * 100]) == [0.0, -0.5, -1.0]
    assert weights == [1.0, 1.0]
    rows = [{"id": "a", "pass_rate": 0.2}, {"id": "b", "pass_rate": 0.8}, {"id": "c", "pass_rate": 0.5}]
    assert [r["id"] for r in order_prompts(rows, "easy_to_hard")] == ["b", "c", "a"]


def test_build_trl_config_drops_unknown_fields():
    @dataclasses.dataclass
    class Cfg:
        beta: float = 0.1
        output_dir: str = "x"
    c, dropped = build_trl_config(Cfg, {"beta": 0.2, "not_in_this_version": 1, "output_dir": "o"})
    assert c.beta == 0.2 and dropped == ["not_in_this_version"]


def test_lm_eval_command_has_lora_and_fp8():
    c = load_config("configs/experiments/code/S.yaml", seed=1)
    cmd = lm_eval_command(c, "runs/code/S/s1/adapter", "out")
    margs = cmd[cmd.index("--model_args") + 1]
    assert "enable_lora=True" in margs and "lora_local_path=runs/code/S/s1/adapter" in margs and "kv_cache_dtype=fp8" in margs
    assert "--confirm_run_unsafe_code" in cmd and "--apply_chat_template" in cmd
