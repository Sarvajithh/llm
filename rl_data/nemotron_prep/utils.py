"""Small, dependency-free helpers shared by all modules."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

_MISSING = object()


class Reject(Exception):
    """Raised anywhere in the pipeline to drop a record WITH a countable reason."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.detail = str(detail)[:300]


def get_path(obj: Any, path: str, default: Any = None) -> Any:
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def first_present(rec: Any, candidates, allow_empty: bool = False) -> Tuple[Optional[str], Any]:
    """Return (path, value) of the first candidate holding a non-empty value.

    allow_empty=True: if no candidate is non-empty, fall back to the first candidate that
    EXISTS but is empty, so callers can report 'empty_response' rather than 'missing field'.
    """
    first_empty = None
    for c in candidates or []:
        v = get_path(rec, c, _MISSING)
        if v is _MISSING or v is None:
            continue
        empty = (isinstance(v, (list, dict)) and len(v) == 0) or (isinstance(v, str) and not v.strip())
        if empty:
            if first_empty is None:
                first_empty = (c, v)
            continue
        return c, v
    if allow_empty and first_empty is not None:
        return first_empty
    return None, None


def remove_path(d: Any, path: str) -> Any:
    """Copy of dict `d` without the dotted `path` (parents are copied, not mutated)."""
    parts = path.split(".")
    if not isinstance(d, dict) or parts[0] not in d:
        return d
    if len(parts) == 1:
        return {k: v for k, v in d.items() if k != parts[0]}
    child = remove_path(d[parts[0]], ".".join(parts[1:]))
    out = dict(d)
    if child == {}:
        out.pop(parts[0])
    else:
        out[parts[0]] = child
    return out


def flatten_content(c: Any) -> str:
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for p in c:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                t = p.get("text") or p.get("content")
                if isinstance(t, str):
                    parts.append(t)
        return "\n".join(parts)
    if isinstance(c, dict):
        t = c.get("text") or c.get("content")
        return t if isinstance(t, str) else ""
    return str(c)


ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
            "bot": "assistant", "model": "assistant", "system": "system", "developer": "system",
            "tool": "tool", "function": "tool"}


def normalize_messages(raw: Any) -> Optional[List[Dict[str, Any]]]:
    """-> [{'role','content', optional 'reasoning','tool_calls'}] or None if not a valid chat.

    Unknown roles return None (we do not guess)."""
    if isinstance(raw, str):
        s = raw.strip()
        if not s.startswith("["):
            return None
        try:
            raw = json.loads(s)
        except Exception:
            return None
    if not isinstance(raw, list) or not raw:
        return None
    out = []
    for m in raw:
        if not isinstance(m, dict):
            return None
        role = m.get("role", m.get("from"))
        role = ROLE_MAP.get(str(role).lower()) if role is not None else None
        if role is None:
            return None
        content = flatten_content(m.get("content", m.get("value", m.get("text"))))
        msg: Dict[str, Any] = {"role": role, "content": content}
        rc = m.get("reasoning_content") or m.get("reasoning") or m.get("thinking")
        if isinstance(rc, str) and rc.strip():
            msg["reasoning"] = rc
        if m.get("tool_calls"):
            msg["tool_calls"] = m["tool_calls"]
        out.append(msg)
    return out


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def normalize_text(s: str) -> str:
    """NFC, LF newlines, control chars removed, outer whitespace trimmed.
    Interior whitespace is untouched so code indentation survives."""
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _CTRL.sub("", s)
    return s.strip()


def dedup_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def stable_hash(*parts: str) -> str:
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(p.encode("utf-8", "replace"))
        h.update(b"\x1f")
    return h.hexdigest()


def json_default(o: Any) -> Any:
    if isinstance(o, (bytes, bytearray)):
        return o.decode("utf-8", "replace")
    return str(o)


def short(s: str, n: int = 200) -> str:
    s = s if isinstance(s, str) else str(s)
    return s if len(s) <= n else s[:n] + "…"
