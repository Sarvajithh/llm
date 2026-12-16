"""GRPO with vLLM rollouts on one GPU, continuing the expert's adapter.

Rewards come from the same Scorer as RFT/DPO/eval (math-verify; sandbox partial credit for code).
Defaults follow DAPO / Dr.GRPO: token-level loss, no per-group std scaling, clip-higher, truncated
completions masked, beta = 0 (no reference model), plus a soft overlong penalty. Prompts should be the
pass-rate-filtered file from `passrate-filter` (base pass rate in [1/8, 7/8]), optionally ordered easy -> hard.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import save_resolved
from src.data import generation_rows, grpo_dataset_rows
from src.rewards import Scorer
from src.training.backend import cuda_memory_env, load_for_training, save_adapter
from src.training.common import ResourceCallback, build_trl_config, common_args, to_hf_dataset

GRPO_DEFAULTS = {
    "loss_type": "dapo", "scale_rewards": "none", "beta": 0.0, "epsilon": 0.2, "epsilon_high": 0.28,
    "mask_truncated_completions": True, "num_generations": 6, "max_prompt_length": 1024,
    "max_completion_length": 3072, "temperature": 1.0, "top_p": 1.0, "use_vllm": True,
    "learning_rate": 1e-6, "per_device_train_batch_size": 6, "gradient_accumulation_steps": 4,
    "log_completions": True, "num_iterations": 1,
}


def make_reward_funcs(scorer: Scorer, overlong: dict[str, Any] | None, max_completion_length: int):
    def correctness(prompts, completions, verifier_json, thinking, **_):
        texts = [c if isinstance(c, str) else (c[-1]["content"] if c else "") for c in completions]
        return scorer.score_batch(texts, [json.loads(v) for v in verifier_json], list(thinking))

    funcs, weights = [correctness], [1.0]
    if overlong and overlong.get("buffer"):
        buf, cap = int(overlong["buffer"]), max_completion_length

        def overlong_penalty(prompts, completions, completion_ids=None, **_):
            if completion_ids is None:
                return [0.0] * len(completions)
            out = []
            for ids in completion_ids:      # DAPO soft overlong punishment: linear in the last `buffer` tokens
                n = len(ids)
                out.append(0.0 if n <= cap - buf else max(-1.0, (cap - buf - n) / buf))
            return out
        funcs.append(overlong_penalty)
        weights.append(float(overlong.get("weight", 1.0)))
    return funcs, weights


def order_prompts(rows: list[dict[str, Any]], curriculum: str | None) -> list[dict[str, Any]]:
    if curriculum in (None, "", "none"):
        return rows
    if curriculum == "easy_to_hard":
        return sorted(rows, key=lambda r: (-(r.get("pass_rate") if r.get("pass_rate") is not None else 0.5), r["id"]))
    raise ValueError(f"unknown curriculum {curriculum!r}")


def run_grpo(cfg: dict[str, Any]) -> Path:
    cuda_memory_env()
    g = {**GRPO_DEFAULTS, **cfg["grpo"]}
    cfg["grpo"] = g
    model, tok = load_for_training(cfg, for_grpo=True)
    from trl import GRPOConfig, GRPOTrainer

    rows = order_prompts(generation_rows(g["train"], g.get("limit"),
                                         None if g.get("curriculum") else cfg.get("seed", 1)), g.get("curriculum"))
    scorer = Scorer(cfg.get("sandbox"), g.get("use_math_verify"))
    funcs, weights = make_reward_funcs(scorer, g.get("overlong"), g["max_completion_length"])
    args = common_args(cfg, {k: v for k, v in g.items() if k not in ("overlong", "curriculum", "use_math_verify")})
    args["reward_weights"] = weights
    if g.get("curriculum"):
        args["shuffle_dataset"] = False
    if cfg.get("backend") == "trl" and g["use_vllm"]:
        args.setdefault("vllm_mode", "colocate")
        args.setdefault("vllm_enable_sleep_mode", True)
    targs, dropped = build_trl_config(GRPOConfig, args)
    if g.get("curriculum") and "shuffle_dataset" in dropped:
        raise RuntimeError("curriculum needs GRPOConfig.shuffle_dataset (newer TRL)")
    trainer = GRPOTrainer(model=model, reward_funcs=funcs, args=targs,
                          train_dataset=to_hf_dataset(grpo_dataset_rows(rows)), processing_class=tok,
                          callbacks=[ResourceCallback(cfg["run_dir"])])
    save_resolved(cfg, cfg["run_dir"])
    trainer.train(resume_from_checkpoint=cfg.get("resume") or None)
    return save_adapter(trainer.model, tok, Path(cfg["run_dir"]) / "adapter", cfg)
