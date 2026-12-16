"""SFT (distillation, RFT): completion-only loss on pre-rendered Qwen3 prompt/completion text."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import save_resolved
from src.data import sft_rows
from src.training.backend import cuda_memory_env, load_for_training, save_adapter
from src.training.common import ResourceCallback, build_trl_config, common_args, to_hf_dataset


def run_sft(cfg: dict[str, Any]) -> Path:
    cuda_memory_env()
    model, tok = load_for_training(cfg)          # Unsloth must be imported before trl
    from trl import SFTConfig, SFTTrainer

    s = cfg["sft"]
    train = sft_rows(s["train"], tok, s.get("limit"))
    val = sft_rows(s["validation"], tok, s.get("eval_limit", 500)) if s.get("validation") else None
    args = common_args(cfg, s)
    args.update({"max_length": cfg["model"]["max_seq_length"], "completion_only_loss": True,
                 "dataset_num_proc": 1, "include_num_input_tokens_seen": True})
    if val:
        args.setdefault("eval_strategy", "steps")
        args.setdefault("eval_steps", args.get("save_steps", 200))
    targs, _ = build_trl_config(SFTConfig, args)
    trainer = SFTTrainer(model=model, args=targs, train_dataset=to_hf_dataset(train),
                         eval_dataset=to_hf_dataset(val) if val else None, processing_class=tok,
                         callbacks=[ResourceCallback(cfg["run_dir"])])
    save_resolved(cfg, cfg["run_dir"])
    trainer.train(resume_from_checkpoint=cfg.get("resume") or None)
    return save_adapter(trainer.model, tok, Path(cfg["run_dir"]) / "adapter", cfg)
