"""Math answer verification: math-verify when installed, a conservative fallback otherwise.

Only the final answer counts: in thinking mode the text after </think> (a completion with no closing
</think> was truncated mid-reasoning and scores 0).
"""
from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def answer_region(text: str, thinking: bool) -> str | None:
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if thinking and "<think>" in text:
        return None
    return text


def last_boxed(text: str) -> str | None:
    starts = [m.end() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    for start in reversed(starts):
        depth = 1
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i].strip()
    return None


def _num(s: str) -> float | None:
    s = s.replace(",", "").replace("\\!", "").replace("$", "").strip()
    m = re.fullmatch(r"\\[dt]?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(-?\d+)\s*\}", s) or re.fullmatch(r"(-?\d+)\s*/\s*(-?\d+)", s)
    if m:
        try:
            return float(Fraction(int(m.group(1)), int(m.group(2))))
        except ZeroDivisionError:
            return None
    if re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s):
        v = float(s)
        return v if math.isfinite(v) else None
    return None


def _norm(s: str) -> str:
    s = re.sub(r"\\(?:left|right|displaystyle|,|;|!|\s)", "", s)
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("$", "")
    return re.sub(r"\s+", "", s).rstrip(".").lower()


def fallback_equal(pred: str, gold: str) -> bool:
    a, b = _num(pred), _num(gold)
    if a is not None and b is not None:
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
    return _norm(pred) == _norm(gold)


try:  # pragma: no cover - exercised only when math-verify is installed
    from math_verify import parse as _mv_parse, verify as _mv_verify
    HAVE_MATH_VERIFY = True
except Exception:  # noqa: BLE001
    HAVE_MATH_VERIFY = False


def math_score(completion: str, verifier: dict[str, Any], thinking: bool = True,
               use_math_verify: bool | None = None) -> float:
    gold = verifier.get("expected_answer_clean") or verifier.get("expected_answer")
    if gold is None or str(gold).strip() == "":
        return 0.0
    region = answer_region(completion, thinking)
    if region is None:
        return 0.0
    use_mv = HAVE_MATH_VERIFY if use_math_verify is None else use_math_verify
    if use_mv:
        try:
            g = _mv_parse(f"${gold}$") or _mv_parse(str(gold))
            p = _mv_parse(region)
            if g and p:
                return float(bool(_mv_verify(g, p)))
        except Exception:  # noqa: BLE001 - parser failures count as wrong, never crash training
            pass
    pred = last_boxed(region)
    return float(pred is not None and fallback_equal(pred, str(gold)))
