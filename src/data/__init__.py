"""Turn `rl_data build` outputs into trainer datasets.

Everything is pre-rendered text in the Qwen3 chat format, so SFT, sampling, GRPO and evaluation see
byte-identical prompts:
  prompt     = chat template up to and including "<|im_start|>assistant\\n"
               (non-thinking: plus the empty "<think>\\n\\n</think>\\n\\n" block, as enable_thinking=False renders it)
  completion = assistant text (with "<think>…</think>" when thinking) + "<|im_end|>"
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable, Iterator

END = "<|im_end|>"
EMPTY_THINK = "<think>\n\n</think>\n\n"


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def as_messages(prompt: Any) -> list[dict[str, str]]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    return [{"role": m["role"], "content": m.get("content") or ""} for m in prompt]


def render_prompt(tokenizer, messages: list[dict[str, str]], thinking: bool) -> str:
    try:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=thinking)
    except TypeError:
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if not thinking and not text.endswith(EMPTY_THINK):
        text += EMPTY_THINK
    return text


def completion_text(response: str, thinking: bool) -> str:
    resp = response.strip()
    if not thinking and resp.startswith("<think>"):
        # a non-thinking pool must not teach reasoning blocks; keep only the answer
        resp = resp.split("</think>", 1)[-1].strip()
    return resp + END


def sft_rows(paths: list[str], tokenizer, limit: int | None = None) -> list[dict[str, str]]:
    """Build-output SFT records -> {prompt, completion} (completion-only loss)."""
    rows = []
    for p in paths:
        for rec in iter_jsonl(p):
            thinking = (rec.get("build") or {}).get("thinking", True)
            if "completion" in rec and isinstance(rec.get("prompt"), str):   # RFT output is already rendered
                rows.append({"prompt": rec["prompt"], "completion": rec["completion"]})
            else:
                rows.append({"prompt": render_prompt(tokenizer, as_messages(rec["prompt"]), thinking),
                             "completion": completion_text(rec["response"], thinking)})
            if limit and len(rows) >= limit:
                return rows
    return rows


def generation_rows(paths: list[str], limit: int | None = None, shuffle_seed: int | None = None) -> list[dict[str, Any]]:
    """generation_*.jsonl (or pass-rate-filtered prompt files) -> rows for sampling / GRPO."""
    rows = []
    for p in paths:
        rows += read_jsonl(p)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(rows)
    return rows[:limit] if limit else rows


def grpo_dataset_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """TRL GRPO wants flat, schema-stable columns: the verifier travels as a JSON string."""
    return [{"prompt": r["prompt"], "id": r["id"], "verifier_json": json.dumps(r["verifier"], ensure_ascii=False),
             "thinking": bool(r.get("thinking", True))} for r in rows]
