"""Offline sampling with vLLM (FP8 KV cache, LoRA adapter): k completions per prompt.

Input: generation_*.jsonl rows ({id, prompt, verifier, thinking, ...}) from `rl_data build`.
Output: one line per prompt: {id, prompt, verifier, thinking, samples: [{text, n_tokens, finish_reason}]}.
Resumable: ids already in the output file are skipped, so a crashed run continues where it stopped.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from src.data import END, generation_rows, iter_jsonl

log = logging.getLogger(__name__)

SAMPLING_DEFAULTS = {"k": 8, "temperature": 0.6, "top_p": 0.95, "max_tokens": 4096, "batch_prompts": 256,
                     "gpu_memory_utilization": 0.85, "kv_cache_dtype": "fp8", "max_model_len": 6144,
                     "enforce_eager": False, "max_num_seqs": 64}


def done_ids(out_path: Path) -> set[str]:
    if not out_path.exists():
        return set()
    ids = set()
    for r in iter_jsonl(out_path):
        ids.add(r["id"])
    return ids


def make_llm(cfg: dict[str, Any], s: dict[str, Any], adapter: str | None):
    from vllm import LLM
    kw = dict(model=cfg["model"]["name"], tokenizer=cfg["model"].get("chat_template_from") or cfg["model"]["name"],
              gpu_memory_utilization=s["gpu_memory_utilization"], kv_cache_dtype=s["kv_cache_dtype"],
              max_model_len=s["max_model_len"], seed=cfg.get("seed", 1), enforce_eager=s["enforce_eager"],
              max_num_seqs=s["max_num_seqs"], dtype="bfloat16")
    if adapter:
        kw.update(enable_lora=True, max_lora_rank=max(cfg["lora"]["r"] * (2 if cfg["lora"].get("init") == "pissa" else 1), 8))
    return LLM(**kw)


def sample(cfg: dict[str, Any], prompts_paths: list[str], out_path: str | Path, adapter: str | None = None,
           overrides: dict[str, Any] | None = None, limit: int | None = None) -> Path:
    from vllm import SamplingParams
    from vllm.lora.request import LoRARequest

    s = {**SAMPLING_DEFAULTS, **cfg.get("sampling", {}), **(overrides or {})}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = generation_rows(prompts_paths, limit)
    skip = done_ids(out)
    rows = [r for r in rows if r["id"] not in skip]
    log.info("sampling %d prompts x %d (%d already done) -> %s", len(rows), s["k"], len(skip), out)
    if not rows:
        return out
    llm = make_llm(cfg, s, adapter)
    params = SamplingParams(n=s["k"], temperature=s["temperature"], top_p=s["top_p"], max_tokens=s["max_tokens"],
                            stop=[END], seed=cfg.get("seed", 1))
    lora = LoRARequest("expert", 1, adapter) if adapter else None
    with open(out, "a", encoding="utf-8") as fh:
        for i in range(0, len(rows), s["batch_prompts"]):
            batch = rows[i:i + s["batch_prompts"]]
            results = llm.generate([r["prompt"] for r in batch], params, lora_request=lora, use_tqdm=True)
            for r, res in zip(batch, results):
                samples = [{"text": o.text, "n_tokens": len(o.token_ids), "finish_reason": o.finish_reason}
                           for o in res.outputs]
                fh.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "verifier": r["verifier"],
                                     "thinking": r.get("thinking", True), "expert": r.get("expert"),
                                     "subdomain": r.get("subdomain"), "samples": samples}, ensure_ascii=False) + "\n")
            fh.flush()
    return out
