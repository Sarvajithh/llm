"""From sampled completions to training data: scores, pass rates, RFT sets, on-policy DPO pairs.

score     : samples.jsonl -> scored.jsonl (each sample gets `score`; a truncated sample scores 0)
passrate  : scored.jsonl  -> prompts with base pass rate in [lo, hi] (GRPO prompts, with `pass_rate`)
rft       : scored.jsonl  -> {prompt, completion} rows: correct samples, shortest first, up to n per prompt
dpo       : scored.jsonl  -> {prompt, chosen, rejected}: chosen = a shortest correct sample, rejected = an
            incorrect one (not truncated), both under max_tokens; up to m pairs per prompt
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Iterable, Iterator

from src.data import END, iter_jsonl, write_jsonl
from src.rewards import Scorer


def score_file(samples_path: str | Path, out_path: str | Path, scorer: Scorer, chunk: int = 64) -> int:
    def rows() -> Iterator[dict[str, Any]]:
        buf: list[dict[str, Any]] = []
        for r in iter_jsonl(samples_path):
            buf.append(r)
            if len(buf) >= chunk:
                yield from _score_rows(buf, scorer)
                buf = []
        if buf:
            yield from _score_rows(buf, scorer)
    return write_jsonl(out_path, rows())


def _score_rows(rows: list[dict[str, Any]], scorer: Scorer) -> list[dict[str, Any]]:
    texts, vers, think, where = [], [], [], []
    for i, r in enumerate(rows):
        for j, s in enumerate(r["samples"]):
            if s.get("finish_reason") == "length":
                s["score"] = 0.0
                continue
            texts.append(s["text"]); vers.append(r["verifier"]); think.append(r.get("thinking", True)); where.append((i, j))
    for (i, j), sc in zip(where, scorer.score_batch(texts, vers, think) if texts else []):
        rows[i]["samples"][j]["score"] = sc
    for r in rows:
        sc = [s["score"] for s in r["samples"]]
        r["mean_score"] = sum(sc) / len(sc) if sc else 0.0
        r["pass_rate"] = sum(1 for x in sc if x >= 1.0) / len(sc) if sc else 0.0
    return rows


def passrate_filter(scored: Iterable[dict[str, Any]], lo: float, hi: float, use: str = "pass_rate") -> list[dict[str, Any]]:
    out = []
    for r in scored:
        v = r[use]
        if lo - 1e-9 <= v <= hi + 1e-9:
            out.append({"id": r["id"], "prompt": r["prompt"], "verifier": r["verifier"], "thinking": r.get("thinking", True),
                        "expert": r.get("expert"), "subdomain": r.get("subdomain"), "pass_rate": r["pass_rate"],
                        "mean_score": r["mean_score"]})
    return out


def rft_rows(scored: Iterable[dict[str, Any]], per_prompt: int = 1, max_tokens: int | None = None) -> list[dict[str, Any]]:
    out = []
    for r in scored:
        good = sorted((s for s in r["samples"] if s.get("score", 0) >= 1.0
                       and (not max_tokens or s["n_tokens"] <= max_tokens)), key=lambda s: s["n_tokens"])
        seen = set()
        for s in good:
            key = s["text"].strip()
            if key in seen:
                continue
            seen.add(key)
            out.append({"id": r["id"], "prompt": r["prompt"], "completion": s["text"].rstrip() + END,
                        "n_tokens": s["n_tokens"], "source": "rft"})
            if len(seen) >= per_prompt:
                break
    return out


def dpo_pairs(scored: Iterable[dict[str, Any]], pairs_per_prompt: int = 1, max_tokens: int | None = 4096,
              seed: int = 1, min_margin: float = 0.5) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    out = []
    for r in scored:
        ok = [s for s in r["samples"] if not max_tokens or s["n_tokens"] <= max_tokens]
        best = max((s.get("score", 0) for s in ok), default=0)
        chosen = sorted((s for s in ok if s.get("score", 0) >= 1.0), key=lambda s: s["n_tokens"])
        if not chosen and best > 0:      # code: partial credit, best-scoring as chosen
            chosen = sorted((s for s in ok if s.get("score", 0) == best), key=lambda s: s["n_tokens"])
        if not chosen:
            continue
        top = chosen[0].get("score", 0)
        rejected = [s for s in ok if s.get("finish_reason") != "length" and top - s.get("score", 0) >= min_margin]
        rng.shuffle(rejected)
        for k, rej in enumerate(rejected[:pairs_per_prompt]):
            ch = chosen[min(k, len(chosen) - 1)]
            out.append({"id": r["id"], "prompt": r["prompt"], "chosen": ch["text"].rstrip() + END,
                        "rejected": rej["text"].rstrip() + END, "chosen_score": ch.get("score"),
                        "rejected_score": rej.get("score")})
    return out


def write(path: str | Path, rows: list[dict[str, Any]]) -> int:
    return write_jsonl(Path(path), rows)
