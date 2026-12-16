"""Merge an expert adapter into the base (for GGUF/Ollama export) and convert with llama.cpp."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def merge_adapter(base_model: str, adapter: str, out_dir: str, chat_template_from: str | None = None) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(adapter)
    if chat_template_from:
        tok.chat_template = AutoTokenizer.from_pretrained(chat_template_from).chat_template
    tok.save_pretrained(out)


def export_gguf(llama_cpp: str, hf_dir: str, out_gguf: str, quantization: str = "Q4_K_M") -> str:
    root = Path(llama_cpp)
    conv, quant = root / "convert_hf_to_gguf.py", root / "build" / "bin" / "llama-quantize"
    if not conv.is_file() or not quant.is_file():
        raise FileNotFoundError(f"llama.cpp converter or llama-quantize not found under {root}")
    f16 = str(Path(out_gguf).with_suffix(".f16.gguf"))
    subprocess.run([sys.executable, str(conv), hf_dir, "--outfile", f16, "--outtype", "f16"], check=True)
    subprocess.run([str(quant), f16, out_gguf, quantization], check=True)
    return out_gguf
