"""Model loading for training: Unsloth (default) or plain Transformers + PEFT (fallback).

Both return (model, tokenizer) with a trainable LoRA adapter on a 4-bit base:
  - a new adapter (lora.init: default | pissa), or
  - the adapter of an earlier stage (`init_adapter`), so each expert stays ONE adapter across SFT -> DPO -> GRPO.
The tokenizer gets the Qwen3 chat template (from `model.chat_template_from`) and <|im_end|> as EOS, so
generation stops at the end of an assistant turn.

PiSSA with a 4-bit base (QPiSSA) needs a one-off `prepare-pissa`: the principal components are taken from
the bf16 weights, the residual base is saved and quantized at load time, and the adapter is converted
back to a plain LoRA (relative to the original base) when saved, so vLLM can serve it.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
CHAT_EOS = "<|im_end|>"


def _set_chat_tokens(tokenizer, cfg: dict[str, Any]):
    src = cfg["model"].get("chat_template_from")
    if src:
        from transformers import AutoTokenizer
        tokenizer.chat_template = AutoTokenizer.from_pretrained(src).chat_template
    if tokenizer.chat_template is None:
        raise ValueError("tokenizer has no chat template: set model.chat_template_from (e.g. Qwen/Qwen3-1.7B)")
    tokenizer.eos_token = CHAT_EOS
    if tokenizer.pad_token is None or tokenizer.pad_token == CHAT_EOS:
        tokenizer.pad_token = "<|endoftext|>"
    return tokenizer


def _fix_generation_eos(model, tokenizer) -> None:
    eos = tokenizer.convert_tokens_to_ids(CHAT_EOS)
    gc = getattr(model, "generation_config", None)
    if gc is not None:
        gc.eos_token_id = eos
        gc.pad_token_id = tokenizer.pad_token_id


def base_and_init(cfg: dict[str, Any]) -> tuple[str, str | None]:
    """Model to load and adapter to start from (PiSSA residual base + its initial adapter, when prepared)."""
    name, init_adapter = cfg["model"]["name"], cfg.get("init_adapter")
    if cfg["lora"].get("init") == "pissa":
        pdir = Path(cfg["lora"].get("pissa_dir") or "")
        if not (pdir / "residual").is_dir():
            raise FileNotFoundError(f"lora.init=pissa needs `prepare-pissa` output in {pdir} (residual/, init/)")
        name = str(pdir / "residual")
        init_adapter = init_adapter or str(pdir / "init")
    return name, init_adapter


def load_for_training(cfg: dict[str, Any], for_grpo: bool = False):
    backend = cfg.get("backend", "unsloth")
    if backend == "unsloth":
        return _load_unsloth(cfg, for_grpo)
    if backend == "trl":
        return _load_peft(cfg)
    raise ValueError(f"backend must be unsloth or trl, got {backend!r}")


def _lora_kwargs(cfg):
    lc = cfg["lora"]
    return {"r": lc["r"], "lora_alpha": lc["alpha"], "lora_dropout": lc.get("dropout", 0.0),
            "target_modules": lc["targets"], "bias": "none"}


def _load_unsloth(cfg: dict[str, Any], for_grpo: bool):
    try:
        from unsloth import FastLanguageModel  # must be imported before transformers/trl
    except ImportError as e:
        raise RuntimeError("Unsloth is not installed: `uv sync --extra unsloth`, or set backend: trl") from e
    if cfg["lora"].get("init") == "pissa":
        raise RuntimeError("PiSSA init is wired for backend: trl (PEFT). Use lora.init: default with Unsloth, "
                           "or backend: trl for the PiSSA arm")
    m = cfg["model"]
    name, init_adapter = base_and_init(cfg)
    kw: dict[str, Any] = {"max_seq_length": m["max_seq_length"], "load_in_4bit": m.get("load_in_4bit", True),
                          "dtype": None}
    if for_grpo and cfg.get("grpo", {}).get("use_vllm", True):
        g = cfg["grpo"]
        kw.update(fast_inference=True, max_lora_rank=cfg["lora"]["r"],
                  gpu_memory_utilization=g.get("vllm_gpu_memory_utilization", 0.35))
    model, tok = FastLanguageModel.from_pretrained(model_name=init_adapter or name, **kw)
    if not init_adapter:
        model = FastLanguageModel.get_peft_model(
            model, **_lora_kwargs(cfg), use_gradient_checkpointing="unsloth", random_state=cfg.get("seed", 1))
    else:
        _ensure_trainable(model)
    tok = _set_chat_tokens(tok, cfg)
    _fix_generation_eos(model, tok)
    return model, tok


def _ensure_trainable(model) -> None:
    n = 0
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True)
            n += p.numel()
    if n == 0:
        raise RuntimeError("init_adapter loaded but no LoRA parameters found")


def _load_peft(cfg: dict[str, Any]):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    m = cfg["model"]
    name, init_adapter = base_and_init(cfg)
    kw: dict[str, Any] = {"torch_dtype": torch.bfloat16, "device_map": {"": 0},
                          "attn_implementation": m.get("attn_implementation", "sdpa")}
    if m.get("load_in_4bit", True):
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(name, **kw)
    if m.get("load_in_4bit", True):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    if init_adapter:
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **_lora_kwargs(cfg)))
    tok = AutoTokenizer.from_pretrained(m["name"])
    tok = _set_chat_tokens(tok, cfg)
    _fix_generation_eos(model, tok)
    return model, tok


def save_adapter(model, tokenizer, out_dir: str | Path, cfg: dict[str, Any]) -> Path:
    """Save the adapter as a plain LoRA relative to the ORIGINAL base (PiSSA is converted)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if cfg["lora"].get("init") == "pissa":
        init = Path(cfg["lora"]["pissa_dir"]) / "init"
        model.save_pretrained(out, path_initial_model_for_weight_conversion=str(init))
    else:
        model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    meta = {"base_model": cfg["model"]["name"], "lora": cfg["lora"], "expert": cfg["expert"], "arm": cfg["arm"],
            "seed": cfg.get("seed"), "stage": cfg["stage"]}
    (out / "expert_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def prepare_pissa(cfg: dict[str, Any], out_dir: str | Path) -> None:
    """bf16 PiSSA init on CPU/GPU -> residual base (to be loaded in 4-bit) + initial adapter."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(out_dir)
    lc = cfg["lora"]
    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["name"], torch_dtype=torch.bfloat16,
                                                 device_map="cuda" if torch.cuda.is_available() else "cpu")
    pcfg = LoraConfig(task_type="CAUSAL_LM", init_lora_weights=lc.get("pissa_variant", "pissa_niter_16"),
                      **_lora_kwargs(cfg))
    peft_model = get_peft_model(model, pcfg)
    peft_model.peft_config["default"].init_lora_weights = True   # later loads must not re-run the SVD
    peft_model.save_pretrained(out / "init")
    residual = peft_model.unload()
    residual.save_pretrained(out / "residual", safe_serialization=True)
    AutoTokenizer.from_pretrained(cfg["model"]["name"]).save_pretrained(out / "residual")
    (out / "pissa_meta.json").write_text(json.dumps({"base_model": cfg["model"]["name"], "lora": lc}, indent=2),
                                         encoding="utf-8")
    log.info("PiSSA residual base and init adapter written to %s", out)


def cuda_memory_env() -> None:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
