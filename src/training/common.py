"""Shared trainer plumbing: TRL config construction, tracking, VRAM / throughput measurement."""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def build_trl_config(cls, values: dict[str, Any]):
    """Instantiate a TRL *Config with only the fields this TRL version knows; report the rest.

    TRL renames arguments between releases; unknown ones are dropped with a warning instead of crashing a run."""
    known = {f.name for f in dataclasses.fields(cls)}
    used = {k: v for k, v in values.items() if k in known and v is not None}
    dropped = sorted(k for k in values if k not in known)
    if dropped:
        log.warning("%s does not accept %s in this TRL version: ignored", cls.__name__, dropped)
    return cls(**used), dropped


def common_args(cfg: dict[str, Any], section: dict[str, Any]) -> dict[str, Any]:
    tr = cfg.get("tracking", {})
    run_name = f"{cfg['expert']}-{cfg['arm']}-s{cfg.get('seed', 1)}"
    if tr.get("wandb_project"):
        os.environ.setdefault("WANDB_PROJECT", tr["wandb_project"])
    base = {"output_dir": str(Path(cfg["run_dir"]) / "checkpoints"), "run_name": run_name, "seed": cfg.get("seed", 1),
            "data_seed": cfg.get("seed", 1), "report_to": tr.get("report_to", "none"), "bf16": True,
            "logging_steps": 10, "save_strategy": "steps", "save_steps": 200, "save_total_limit": 2,
            "gradient_checkpointing": True, "optim": "paged_adamw_8bit", "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.03, "weight_decay": 0.0, "max_grad_norm": 1.0, "dataloader_num_workers": 0}
    base.update({k: v for k, v in section.items() if k not in ("train", "validation", "limit", "eval_limit")})
    return base


class ResourceCallback:
    """Logs peak VRAM and trained tokens/s; writes run_dir/resources.json at the end (pilot measurements)."""

    def __new__(cls, run_dir: str):
        from transformers import TrainerCallback

        class _CB(TrainerCallback):
            def __init__(self):
                self.t0 = None
                self.tokens = 0

            def on_train_begin(self, args, state, control, **kw):
                import torch
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                self.t0 = time.time()

            def on_log(self, args, state, control, logs=None, **kw):
                import torch
                if logs is None:
                    return
                if torch.cuda.is_available():
                    logs["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
                ntok = getattr(state, "num_input_tokens_seen", 0) or 0
                if ntok and self.t0:
                    logs["tokens_per_s"] = round(ntok / max(1e-6, time.time() - self.t0), 1)

            def on_train_end(self, args, state, control, **kw):
                import torch
                out = {"seconds": round(time.time() - (self.t0 or time.time()), 1),
                       "global_steps": state.global_step,
                       "input_tokens_seen": getattr(state, "num_input_tokens_seen", None)}
                if torch.cuda.is_available():
                    out["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
                    out["gpu"] = torch.cuda.get_device_name(0)
                if out["input_tokens_seen"]:
                    out["tokens_per_s"] = round(out["input_tokens_seen"] / max(1e-6, out["seconds"]), 1)
                Path(run_dir).mkdir(parents=True, exist_ok=True)
                (Path(run_dir) / "resources.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

        return _CB()


def to_hf_dataset(rows: list[dict[str, Any]]):
    from datasets import Dataset
    if not rows:
        raise ValueError("empty dataset")
    return Dataset.from_list(rows)
