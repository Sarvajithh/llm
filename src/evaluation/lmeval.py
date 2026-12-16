"""lm-evaluation-harness on vLLM (FP8 KV cache) with the expert's LoRA adapter.

Builds and runs the `lm_eval` command so the exact invocation is logged next to the results.
"""
from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path
from typing import Any


def lm_eval_command(cfg: dict[str, Any], adapter: str | None, out_dir: str | Path) -> list[str]:
    e = cfg["lm_eval"]
    s = cfg.get("sampling", {})
    margs = {"pretrained": cfg["model"]["name"], "tokenizer": cfg["model"].get("chat_template_from") or cfg["model"]["name"],
             "dtype": "bfloat16", "gpu_memory_utilization": s.get("gpu_memory_utilization", 0.85),
             "kv_cache_dtype": s.get("kv_cache_dtype", "fp8"), "max_model_len": e.get("max_model_len", 8192),
             "seed": cfg.get("seed", 1)}
    if adapter:
        margs.update(enable_lora=True, lora_local_path=adapter,
                     max_lora_rank=cfg["lora"]["r"] * (2 if cfg["lora"].get("init") == "pissa" else 1))
    margs.update(e.get("model_args", {}))
    cmd = ["lm_eval", "--model", "vllm", "--model_args", ",".join(f"{k}={v}" for k, v in margs.items()),
           "--tasks", ",".join(e["tasks"]), "--batch_size", str(e.get("batch_size", "auto")),
           "--output_path", str(out_dir), "--seed", str(cfg.get("seed", 1)), "--log_samples"]
    if e.get("apply_chat_template", True):
        cmd += ["--apply_chat_template"]
        if e.get("system_instruction"):
            cmd += ["--system_instruction", e["system_instruction"]]
    if e.get("num_fewshot") is not None:
        cmd += ["--num_fewshot", str(e["num_fewshot"])]
    if e.get("gen_kwargs"):
        cmd += ["--gen_kwargs", ",".join(f"{k}={v}" for k, v in e["gen_kwargs"].items())]
    if e.get("confirm_run_unsafe_code"):
        # HumanEval/MBPP in lm-eval execute generated code on THIS machine (not in the Docker sandbox):
        # run lm-eval for code inside a throw-away container or VM.
        cmd += ["--confirm_run_unsafe_code"]
    if e.get("limit"):
        cmd += ["--limit", str(e["limit"])]
    return cmd


def run_lm_eval(cfg: dict[str, Any], adapter: str | None, out_dir: str | Path, dry_run: bool = False) -> int:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = lm_eval_command(cfg, adapter, out)
    (out / "command.txt").write_text(shlex.join(cmd) + "\n", encoding="utf-8")
    if dry_run:
        print(shlex.join(cmd))
        return 0
    return subprocess.run(cmd, check=False).returncode


def write_json(path: str | Path, obj: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2), encoding="utf-8")
