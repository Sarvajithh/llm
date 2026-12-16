"""`build`: token filter, shortest-per-problem, held-out split, decontamination, nested sampling, naive variant."""
import json
from pathlib import Path

import pytest

from nemotron_prep.build import (Builder, capped_shares, finalize_build_config, interleave, problem_key,
                                 split_of)
from nemotron_prep.tokens import WhitespaceCounter

SPLIT = {"buckets": 1000, "test": 30, "validation": 20}


def words(n, seed):
    return " ".join(f"w{seed}x{i}" for i in range(n))


def find_problem(split, start=0, prefix="Prove that"):
    """A synthetic problem text that the hash sends to `split`."""
    for i in range(start, start + 100000):
        t = f"{prefix} " + " ".join(f"t{i}w{j}" for j in range(16))
        if split_of(problem_key(t), SPLIT) == split:
            return t
    raise AssertionError


def sft_rec(src, prompt, response, sub="algebra", oid=None):
    return {"prompt": prompt, "response": response, "domain": "mathematics", "subdomain": sub, "source": "x",
            "license": "l", "status": "requires_preference_generation",
            "provenance": {"source_name": src, "source_role": "sft", "original_id": oid or prompt[:40] + response[:10]}}


def rl_rec(src, prompt, ans="7", sub="algebra"):
    return {"prompt": prompt, "domain": "mathematics", "subdomain": sub, "verifier_type": "math_answer",
            "verifier_metadata": {"expected_answer": f"${ans}$", "expected_answer_clean": ans, "expected_answer_kind": "numeric"},
            "source": "x", "license": "l", "provenance": {"source_name": src, "source_role": "rl", "original_id": prompt[:50]}}


def write_stage(root: Path, stage, domain, recs):
    d = root / stage / domain
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "part-00000.jsonl", "a", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r) + "\n")


def cfg(tmp, pools, benchmarks=(), **b):
    return finalize_build_config({
        "build": {"input_dir": str(tmp / "out"), "naive_input_dir": str(tmp / "out_naive"),
                  "output_dir": str(tmp / "experts"), "naive_output_dir": str(tmp / "experts_naive"),
                  "split": SPLIT, "decontamination": {"ngram": 13, "benchmarks": list(benchmarks)}, **b},
        "experts": {"math": {"pools": pools}}})


def read(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


SFT_POOL = {"stage": "dpo_pending", "sources": ["s"], "thinking": True, "max_tokens": 60, "strata": ["subdomain"]}
RL_POOL = {"stage": "grpo", "sources": ["r"], "thinking": True, "max_prompt_tokens": 50, "strata": ["subdomain"]}


def run_build(c, **kw):
    return Builder(c, counter=WhitespaceCounter(), benchmark_loader=kw.pop("loader", lambda bm: []), log=lambda m: None,
                   **kw).run()


def test_problem_key_ignores_instruction_boilerplate_so_split_matches_across_sources():
    a = "Solve this problem. Enclose your final answer in \\boxed{}.\n\nFind all primes p such that p+2 is prime."
    b = "Find all primes p such that p + 2 is prime.\n\nPlease put your final answer within \\boxed{}."
    assert problem_key(a) == problem_key(b)
    assert split_of(problem_key(a), SPLIT) == split_of(problem_key(b), SPLIT)


def test_token_filter_and_shortest_per_problem(tmp_path):
    p = find_problem("train")
    write_stage(tmp_path / "out", "dpo_pending", "mathematics", [
        sft_rec("s", p, words(30, 1), oid="long"), sft_rec("s", p, words(10, 2), oid="short"),
        sft_rec("s", find_problem("train", 500), words(200, 3), oid="too_long")])
    rep = run_build(cfg(tmp_path, {"sft": SFT_POOL}))
    train = read(tmp_path / "experts" / "math" / "sft" / "train.jsonl")
    assert [r["provenance"]["original_id"] for r in train] == ["short"]
    c = rep["pools"]["math/sft"]["counts"]
    assert c["too_many_tokens"] == 1 and c["not_shortest_for_problem"] == 1
    assert rep["pools"]["math/sft"]["token_survival"]["<= 1024"] == round(2 / 3, 4)


def test_heldout_split_and_cross_source_decontamination(tmp_path):
    held = find_problem("test")
    paraphrase = "Solve this problem. Enclose your final answer in \\boxed{}.\n\n" + held + " (from another source)"
    clean = find_problem("train", 2000)
    write_stage(tmp_path / "out", "grpo", "mathematics", [rl_rec("r", held)])
    write_stage(tmp_path / "out", "dpo_pending", "mathematics", [
        sft_rec("s", paraphrase, words(5, 1)), sft_rec("s", clean, words(5, 2))])
    # make sure the paraphrase itself lands in train, otherwise the test is vacuous
    assert split_of(problem_key(paraphrase), SPLIT) == "train"
    rep = run_build(cfg(tmp_path, {"sft": SFT_POOL, "rl": RL_POOL}))
    train = read(tmp_path / "experts" / "math" / "sft" / "train.jsonl")
    assert [r["prompt"] for r in train] == [clean]
    assert rep["pools"]["math/sft"]["contaminated"] == {"heldout_problem": 1}
    test = read(tmp_path / "experts" / "math" / "rl" / "test.jsonl")
    gen = read(tmp_path / "experts" / "math" / "rl" / "generation_test.jsonl")
    assert len(test) == 1 and test[0]["build"]["split"] == "test"
    assert gen[0]["verifier"] == {"type": "math_answer", "expected_answer": "$7$", "expected_answer_clean": "7",
                                  "expected_answer_kind": "numeric"}
    assert gen[0]["prompt"].endswith("<|assistant|>") and gen[0]["messages"][0]["role"] == "user"


def test_benchmark_decontamination_and_missing_benchmark(tmp_path):
    bench_q = "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many"
    p_ok = find_problem("train", 3000)
    write_stage(tmp_path / "out", "dpo_pending", "mathematics", [
        sft_rec("s", "Question: " + bench_q + " clips did she sell?", words(5, 1)), sft_rec("s", p_ok, words(5, 2))])
    bms = [{"name": "gsm8k", "hf_id": "x", "files": ["f"], "fields": ["question"]}]
    c = cfg(tmp_path, {"sft": SFT_POOL}, benchmarks=bms)
    rep = run_build(c, loader=lambda bm: [bench_q])
    train = read(tmp_path / "experts" / "math" / "sft" / "train.jsonl")
    if split_of(problem_key("Question: " + bench_q + " clips did she sell?"), SPLIT) == "train":
        assert rep["pools"]["math/sft"]["contaminated"] == {"benchmark:gsm8k": 1}
    assert [r["prompt"] for r in train] == [p_ok]

    def broken(bm):
        raise ConnectionError("down")

    c2 = cfg(tmp_path / "b", {"sft": SFT_POOL}, benchmarks=bms)
    (tmp_path / "b").mkdir()
    with pytest.raises(RuntimeError):
        run_build(c2, loader=broken)
    rep = run_build(c2, loader=broken, allow_missing_benchmarks=True)
    assert any("gsm8k" in w for w in rep["warnings"])


def test_nested_stratified_sampling(tmp_path):
    recs = []
    i = 0
    for sub, n in (("algebra", 30), ("geometry", 6), ("number_theory", 4)):
        for _ in range(n):
            recs.append(sft_rec("s", find_problem("train", 10000 + i * 7, prefix=f"Show {sub}"), words(5, i), sub=sub))
            i += 1
    write_stage(tmp_path / "out", "dpo_pending", "mathematics", recs)

    def train_ids(budget, out):
        pool = {**SFT_POOL, "budget": {"items": budget}}
        run_build(cfg(tmp_path, {"sft": pool}, output_dir=str(tmp_path / out)))
        rows = read(tmp_path / out / "math" / "sft" / "train.jsonl")
        return {r["provenance"]["original_id"]: r for r in rows}

    small, big = train_ids(10, "e10"), train_ids(20, "e20")
    assert len(small) == 10 and len(big) == 20 and set(small) <= set(big)        # nested
    assert sorted(r["build"]["sample_rank"] for r in small.values()) == list(range(10))
    share = sum(1 for r in big.values() if r["subdomain"] == "algebra") / 20
    assert share <= 0.5                                                           # 75% natural share is capped


def test_capped_shares_and_interleave():
    s = capped_shares({"a": 80, "b": 10, "c": 10}, 0.5)
    assert abs(s["a"] - 0.5) < 1e-9 and abs(s["b"] - 0.25) < 1e-9
    assert capped_shares({"a": 9, "b": 1}, 0.35) == {"a": 0.9, "b": 0.1}           # infeasible cap: natural shares
    seq = list(interleave({"a": [1, 2, 3, 4], "b": [10, 20]}, {"a": 2 / 3, "b": 1 / 3}))
    assert sorted(seq) == [1, 2, 3, 4, 10, 20] and seq[:3].count(10) + seq[:3].count(20) == 1


def test_naive_build_truncates_and_keeps_duplicates(tmp_path):
    p = find_problem("train")
    write_stage(tmp_path / "out_naive", "dpo_pending", "mathematics", [
        sft_rec("s", p, words(200, 1), oid="a"), sft_rec("s", p, words(10, 2), oid="b")])
    rep = run_build(cfg(tmp_path, {"sft": SFT_POOL, "rl": RL_POOL}), naive=True)
    train = read(tmp_path / "experts_naive" / "math" / "sft" / "train.jsonl")
    assert sorted(r["provenance"]["original_id"] for r in train) == ["a", "b"]
    cut = next(r for r in train if r["provenance"]["original_id"] == "a")
    assert cut["build"]["truncated"] and len(cut["response"].split()) < 60
    assert "math/rl" not in rep["pools"]                                         # naive variant: SFT pools only
