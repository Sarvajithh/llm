"""On-policy DPO (+ NLL on chosen, i.e. RPO) continuing the SFT/RFT adapter.

The reference policy is the starting adapter: it is loaded a second time as a frozen adapter named
"reference" (TRL model_adapter_name / ref_adapter_name), so no merged copy of the model is needed.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import save_resolved
from src.data import read_jsonl
from src.training.backend import cuda_memory_env, load_for_training, save_adapter
from src.training.common import ResourceCallback, build_trl_config, common_args, to_hf_dataset


def run_dpo(cfg: dict[str, Any]) -> Path:
    if not cfg.get("init_adapter"):
        raise ValueError("DPO continues an earlier adapter: set init_adapter (the RFT or SFT adapter)")
    cuda_memory_env()
    model, tok = load_for_training(cfg)
    from trl import DPOConfig, DPOTrainer

    model.load_adapter(cfg["init_adapter"], adapter_name="reference", is_trainable=False)
    model.set_adapter("default")
    d = cfg["dpo"]
    rows = [r for p in d["train"] for r in read_jsonl(p)]
    rows = [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows][: d.get("limit")]
    val = [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}
           for p in d.get("validation") or [] for r in read_jsonl(p)][: d.get("eval_limit", 300)]
    args = common_args(cfg, d)
    args.update({"model_adapter_name": "default", "ref_adapter_name": "reference",
                 "max_length": d.get("max_length", 4096), "max_prompt_length": d.get("max_prompt_length", 1024),
                 "beta": d.get("beta", 0.1), "rpo_alpha": d.get("rpo_alpha", 1.0), "loss_type": d.get("loss_type", "sigmoid"),
                 "include_num_input_tokens_seen": True})
    if val:
        args.setdefault("eval_strategy", "steps")
        args.setdefault("eval_steps", args.get("save_steps", 200))
    targs, dropped = build_trl_config(DPOConfig, args)
    if "ref_adapter_name" in dropped:
        raise RuntimeError("this TRL version has no ref_adapter_name: upgrade TRL (see pyproject)")
    trainer = DPOTrainer(model=model, ref_model=None, args=targs, train_dataset=to_hf_dataset(rows),
                         eval_dataset=to_hf_dataset(val) if val else None, processing_class=tok,
                         callbacks=[ResourceCallback(cfg["run_dir"])])
    save_resolved(cfg, cfg["run_dir"])
    trainer.train(resume_from_checkpoint=cfg.get("resume") or None)
    model = trainer.model
    if hasattr(model, "delete_adapter"):
        model.delete_adapter("reference")
    return save_adapter(model, tok, Path(cfg["run_dir"]) / "adapter", cfg)
