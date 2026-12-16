"""Token counting with the target model's tokenizer and chat template (Qwen3 by default).

Lengths that decide what fits in training are measured here, in tokens after the chat template,
never in characters. A whitespace counter stands in for offline tests.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

Prompt = Union[str, List[Dict[str, Any]]]


def prompt_messages(prompt: Prompt) -> List[Dict[str, str]]:
    if isinstance(prompt, str):
        return [{"role": "user", "content": prompt}]
    out = []
    for m in prompt:
        if isinstance(m, dict) and "role" in m:
            c = m.get("content")
            out.append({"role": m["role"], "content": c if isinstance(c, str) else str(c or "")})
    return out


class WhitespaceCounter:
    """Offline stand-in: one token per whitespace-separated word."""
    name = "whitespace"

    def count_prompt(self, prompt: Prompt, thinking: bool) -> int:
        return sum(len(m["content"].split()) + 2 for m in prompt_messages(prompt)) + 2

    def count_text(self, text: str) -> int:
        return len(text.split())

    def truncate(self, text: str, max_tokens: int) -> str:
        return " ".join(text.split()[:max(0, max_tokens)])

    def render_prompt(self, prompt: Prompt, thinking: bool) -> str:
        return "\n".join(f"<|{m['role']}|>{m['content']}" for m in prompt_messages(prompt)) + "\n<|assistant|>"


class HFTokenCounter:
    """Counts with a Hugging Face tokenizer. prompt tokens = chat template with the generation prompt
    (enable_thinking per pool); response tokens are counted on the raw response (it includes <think>…</think>
    when reasoning is kept), plus one end-of-turn token."""

    def __init__(self, name: str, revision: Optional[str] = None):
        from transformers import AutoTokenizer
        self.name = name
        self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        self.revision = revision

    def render_prompt(self, prompt: Prompt, thinking: bool) -> str:
        msgs = prompt_messages(prompt)
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=thinking)
        except TypeError:   # templates without the enable_thinking switch
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def count_prompt(self, prompt: Prompt, thinking: bool) -> int:
        return len(self.tok(self.render_prompt(prompt, thinking), add_special_tokens=False)["input_ids"])

    def count_text(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"]) + 1

    def truncate(self, text: str, max_tokens: int) -> str:
        ids = self.tok(text, add_special_tokens=False)["input_ids"][:max(0, max_tokens)]
        return self.tok.decode(ids)


def make_counter(name: Optional[str], revision: Optional[str] = None):
    if not name or name == "whitespace":
        return WhitespaceCounter()
    return HFTokenCounter(name, revision)
