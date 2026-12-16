"""Normalization of extracted messages/text. Verifier payloads (tests, answers) are NEVER normalized."""
from __future__ import annotations

from typing import Any, Dict, List

from .utils import normalize_text


def clean_messages(msgs: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Normalize contents, drop empty messages, strip reasoning/tool fields (already folded into text)."""
    out = []
    for m in msgs:
        c = normalize_text(m["content"])
        if c:
            out.append({"role": m["role"], "content": c})
    return out


def render_prompt_text(msgs: List[Dict[str, str]]) -> str:
    """Canonical text rendering used for filtering, classification and dedup (and output if prompt_format=text)."""
    if len(msgs) == 1 and msgs[0]["role"] == "user":
        return msgs[0]["content"]
    return "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in msgs)


def prompt_for_output(msgs: List[Dict[str, str]], text: str, fmt: str):
    return msgs if fmt == "messages" else text
