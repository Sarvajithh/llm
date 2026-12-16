"""Quality filters. All raise Reject(reason) so every drop is counted and attributable.

Length limits are in characters (no tokenizer dependency). For a specific small-LM context window,
tighten max_*_chars or add a tokenizer-based check downstream."""
from __future__ import annotations

from typing import Any, Dict

from .extract import THINK_BLOCK_RE
from .utils import Reject


def _garbage(text: str, flt: Dict[str, Any], label: str) -> None:
    if text and text.count("\ufffd") / len(text) > flt["max_replacement_char_ratio"]:
        raise Reject(f"{label}_mojibake")


def check_prompt(text: str, flt: Dict[str, Any]) -> None:
    n = len(text)
    if n == 0:
        raise Reject("empty_prompt")
    if n < flt["min_prompt_chars"]:
        raise Reject("prompt_too_short", str(n))
    if n > flt["max_prompt_chars"]:
        raise Reject("prompt_too_long", str(n))
    _garbage(text, flt, "prompt")


def check_response(resp: str, prompt: str, flt: Dict[str, Any], label: str = "response") -> None:
    n = len(resp)
    if n == 0:
        raise Reject(f"empty_{label}")
    if n < flt["min_response_chars"]:
        raise Reject(f"{label}_too_short", str(n))
    if n > flt["max_response_chars"]:
        raise Reject(f"{label}_too_long", str(n))
    _garbage(resp, flt, label)
    if flt["reject_prompt_echo"] and resp.strip() == prompt.strip():
        raise Reject(f"{label}_echoes_prompt")
    if flt["reject_unclosed_think"] and "<think>" in resp and "</think>" not in resp:
        raise Reject(f"{label}_unclosed_think_block")
    if "<think>" in resp and not THINK_BLOCK_RE.sub("", resp).strip():
        raise Reject(f"{label}_no_final_answer_after_reasoning")
    if flt["reject_unbalanced_code_fence"]:
        fences = sum(1 for l in resp.split("\n") if l.lstrip().startswith("```"))
        if fences % 2 == 1:
            raise Reject(f"{label}_unbalanced_code_fence")


def check_pair(chosen: str, rejected: str, flt: Dict[str, Any]) -> None:
    if flt["reject_identical_pair"] and chosen.strip() == rejected.strip():
        raise Reject("chosen_equals_rejected")
    r = flt.get("max_pair_length_ratio")
    if r:
        a, b = len(chosen), len(rejected)
        if max(a, b) / max(min(a, b), 1) > r:
            raise Reject("pair_length_ratio_exceeded", f"{a}/{b}")
