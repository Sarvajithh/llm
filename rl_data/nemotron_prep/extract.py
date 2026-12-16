"""Per-role extraction. Pure functions: raw row -> structured candidate, or raise Reject(reason).

Rules enforced here
  * Field names come from `src["fields"]` only (candidate lists, tried in order).
  * Preference pairs are produced ONLY from explicit chosen/rejected, a pairwise label, or
    scored/ranked candidates. GenRM judge-training prompts are rejected, never parsed into pairs.
  * RL verifier information is never dropped: whatever is not consumed as prompt/answer/tests is
    carried along in verifier_metadata["extra_fields"].
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .utils import (Reject, _MISSING, first_present, flatten_content, get_path,
                    normalize_messages, remove_path, short)

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.S)
# Words that only make sense with earlier turns. Generic pronouns/adverbs (that, this, it, these, those, them,
# also, now) are excluded: they appear in most standalone prompts ("Prove that ...").
REF_RE = re.compile(r"\b(above|previous|earlier|same|again|continue|instead|"
                    r"the code|the function|the error|the answer)\b", re.I)
TEST_KEY_RE = re.compile(r"(unit_?tests?|test_?cases?|tests?|input_output|io_pairs?)$", re.I)


# ----------------------------------------------------------------------------- common
@dataclass
class RecordId:
    value: str
    synthetic: bool


def get_record_id(rec: Dict[str, Any], src: Dict[str, Any], rc: Dict[str, Any]) -> Tuple[RecordId, Optional[str]]:
    p, v = first_present(rec, src["fields"].get("id"))
    if v is not None and not isinstance(v, (dict, list)):
        return RecordId(str(v), False), p
    where = rc.get("file") or rc.get("split") or "stream"
    return RecordId(f"{src['name']}:{where}:{rc['index']}", True), None


def _num(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return None
    return None


def _row_filter_ok(v: Any, op: str, want: Any) -> bool:
    if op == "empty":
        return v in (None, "", [], {})
    if op == "nonempty":
        return v not in (None, "", [], {})
    if op in ("in", "not_in"):
        hit = v in (want or [])
        return hit if op == "in" else not hit
    if op in ("eq", "ne"):
        a, b = _num(v), _num(want)
        same = (a == b) if a is not None and b is not None else v == want
        return same if op == "eq" else not same
    a, b = _num(v), _num(want)
    if a is None or b is None:
        return False
    return {"gte": a >= b, "lte": a <= b, "gt": a > b, "lt": a < b}[op]


def apply_row_filters(rec: Dict[str, Any], filters: Optional[List[Dict[str, Any]]]) -> None:
    """Source-level row selection, e.g. OpenCodeInstruct `average_test_score >= 1.0` (numbers given as strings
    are compared numerically). A failing row is rejected as row_filter:<field>."""
    for rf in filters or []:
        v = get_path(rec, rf["field"])
        if not _row_filter_ok(v, rf.get("op", "eq"), rf.get("value")):
            raise Reject(f"row_filter:{rf['field']}", f"{rf.get('op', 'eq')} {rf.get('value')!r}, got {short(str(v), 60)}")


def collect_meta(rec: Dict[str, Any], src: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in src["fields"].get("meta", []):
        v = get_path(rec, k, _MISSING)
        if v is _MISSING or v is None or v == "":
            continue
        try:
            blob = json.dumps(v, default=str)
        except Exception:
            continue
        out[k] = v if len(blob) <= 2000 else {"_truncated": True, "preview": blob[:500]}
    return out


def record_license(rec: Dict[str, Any], src: Dict[str, Any]) -> Optional[str]:
    _, v = first_present(rec, src["fields"].get("license"))
    return v.strip() if isinstance(v, str) and v.strip() else None


def _is_referential(text: str, ex: Dict[str, Any]) -> bool:
    if len(text) < ex["min_standalone_chars"]:
        return True
    return len(text) <= ex["referential_max_chars"] and bool(REF_RE.search(text))


def select_context(ctx: List[Dict[str, Any]], ex: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Keep the last user turn; widen to earlier turns only when it cannot stand alone."""
    system = [m for m in ctx if m["role"] == "system"]
    turns = [m for m in ctx if m["role"] != "system"]
    users = [i for i, m in enumerate(turns) if m["role"] == "user"]
    if not users:
        raise Reject("no_user_turn")
    last = users[-1]
    start = last
    if last > 0 and _is_referential(turns[last]["content"], ex):
        start = max(0, last - 2 * ex["max_context_turns"])
        while start < last and turns[start]["role"] != "user":
            start += 1
    kept = turns[start: last + 1]
    if ex["keep_system_prompt"]:
        kept = system + kept
    return kept, {"original_num_messages": len(ctx), "context_messages_kept": len(kept),
                  "had_system_prompt": bool(system), "context_expanded": start < last}


# ----------------------------------------------------------------------------- SFT
def _build_response(final: Dict[str, Any], ex: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    content, reasoning, note = final["content"], final.get("reasoning"), {}
    if ex["reasoning"] == "keep":
        if reasoning:
            content = f"<think>\n{reasoning.strip()}\n</think>\n\n{content}"
            note["reasoning_prepended_from_field"] = True
    else:
        if reasoning:
            note["reasoning_field_removed_chars"] = len(reasoning)
        stripped = THINK_BLOCK_RE.sub("", content)
        if stripped != content:
            note["think_block_removed_chars"] = len(content) - len(stripped)
            content = stripped
    return content, note


def _is_tool_turn(m: Dict[str, Any]) -> bool:
    return m["role"] == "tool" or bool(m.get("tool_calls"))


def _final_answer_only(msgs: List[Dict[str, Any]], ex: Dict[str, Any], require_code: bool) -> Dict[str, Any]:
    """Agentic trajectory -> (first user turn, final tool-free assistant answer). Everything between is dropped."""
    system = [m for m in msgs if m["role"] == "system"]
    turns = [m for m in msgs if m["role"] != "system"]
    users = [i for i, m in enumerate(turns) if m["role"] == "user"]
    if not users:
        raise Reject("no_user_turn")
    if len(users) > 1:      # the final answer would reply to a later user turn, not the one we keep
        raise Reject("tool_trajectory_multiple_user_turns", f"{len(users)} user turns")
    end = len(turns)
    while end > 0 and turns[end - 1]["role"] == "assistant" and not turns[end - 1].get("tool_calls") \
            and not turns[end - 1]["content"].strip() and not (turns[end - 1].get("reasoning") or "").strip():
        end -= 1          # trailing empty assistant turns carry nothing
    if end == 0:
        raise Reject("tool_trajectory_no_final_answer", "empty trajectory")
    final = turns[end - 1]
    if final["role"] != "assistant" or final.get("tool_calls") or not final["content"].strip():
        raise Reject("tool_trajectory_no_final_answer",
                     f"final turn is {final['role']}{' with tool_calls' if final.get('tool_calls') else ''}")
    if require_code and "```" not in final["content"]:
        raise Reject("tool_trajectory_no_final_answer", "final answer has no code block")
    first = users[0]
    if end - 1 <= first:
        raise Reject("malformed_turn_order", "final answer precedes the user turn")
    dropped = (end - 1) - first - 1
    prompt_msgs = (system if ex["keep_system_prompt"] else []) + [turns[first]]
    response, resp_info = _build_response(final, ex)
    ctx_info = {"original_num_messages": len(msgs), "context_messages_kept": len(prompt_msgs),
                "had_system_prompt": bool(system), "context_expanded": False,
                "tool_trajectory_mode": "final_answer_only", "tool_turns_dropped": dropped}
    return {"prompt_msgs": prompt_msgs, "response": response, "ctx_info": ctx_info, "resp_info": resp_info}


def _from_messages(msgs: List[Dict[str, Any]], ex: Dict[str, Any], src: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    src = src or {}
    if not ex["allow_tool_trajectories"] and any(_is_tool_turn(m) for m in msgs):
        mode = src.get("tool_trajectories") or ex["tool_trajectories"]
        if mode == "final_answer_only":
            req = src.get("tool_trajectory_require_code_block")
            return _final_answer_only(msgs, ex, ex["tool_trajectory_require_code_block"] if req is None else req)
        raise Reject("tool_use_trajectory")
    idx = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i]["role"] == "assistant"), None)
    if idx is None:
        raise Reject("no_assistant_turn")
    ctx, final = msgs[:idx], msgs[idx]
    if not ctx or ctx[-1]["role"] != "user":
        raise Reject("malformed_turn_order", "final assistant turn is not preceded by a user turn")
    prompt_msgs, ctx_info = select_context(ctx, ex)
    response, resp_info = _build_response(final, ex)
    return {"prompt_msgs": prompt_msgs, "response": response, "ctx_info": ctx_info, "resp_info": resp_info}


def extract_sft(rec: Dict[str, Any], src: Dict[str, Any], ex: Dict[str, Any]) -> Dict[str, Any]:
    f = src["fields"]
    _, raw = first_present(rec, f.get("messages"), allow_empty=True)
    msgs = normalize_messages(raw) if raw is not None else None
    if msgs:
        out = _from_messages(msgs, ex, src)
    else:
        pp, p = first_present(rec, f.get("prompt"), allow_empty=True)
        rp, r = first_present(rec, f.get("response"), allow_empty=True)
        if p is None or r is None:
            raise Reject("schema_unresolved", f"messages={raw is not None} prompt={pp} response={rp}")
        pm = normalize_messages(p) if isinstance(p, (list, str)) else None
        pm = pm or [{"role": "user", "content": flatten_content(p)}]
        rm = normalize_messages(r) if isinstance(r, list) else None
        resp_text = next((m["content"] for m in reversed(rm or []) if m["role"] == "assistant"), None) \
            if rm else flatten_content(r)
        if resp_text is None:
            raise Reject("no_assistant_turn")
        _, rs = first_present(rec, f.get("reasoning"))
        final = {"role": "assistant", "content": resp_text}
        if isinstance(rs, str) and rs.strip():
            final["reasoning"] = rs
        out = _from_messages(pm + [final], ex, src)
    out["meta"] = collect_meta(rec, src)
    return out


# ----------------------------------------------------------------------------- preference
def _judge_like(text: str, pc: Dict[str, Any]) -> bool:
    return any(re.search(m, text) for m in pc["judge_markers"])


def _resp_text(x: Any) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        msgs = normalize_messages(x)
        t = next((m["content"] for m in reversed(msgs or []) if m["role"] == "assistant"), None)
        if t is None:
            raise Reject("malformed_response", "no assistant turn in response list")
        return t
    if isinstance(x, dict):
        return flatten_content(x)
    raise Reject("malformed_response", type(x).__name__)


def _prompt_for_pairs(rec, f, ex):
    p_path, p = first_present(rec, f.get("prompt"))
    if p is None:
        raise Reject("no_prompt")
    if isinstance(p, list):
        msgs = normalize_messages(p)
        if not msgs:
            raise Reject("malformed_messages", p_path)
    elif isinstance(p, str):
        msgs = [{"role": "user", "content": p}]
    else:
        raise Reject("malformed_prompt", type(p).__name__)
    if msgs[-1]["role"] != "user":
        raise Reject("prompt_not_ending_with_user_turn")
    kept, _ = select_context(msgs, ex)
    return kept


def _winner(value: Any, pc: Dict[str, Any]) -> Tuple[str, Optional[float]]:
    if isinstance(value, str):
        v = value.strip().lower()
        if v in pc["tie_labels"]:
            return "tie", 0
        if v in pc["string_first_labels"]:
            return "a", None
        if v in pc["string_second_labels"]:
            return "b", None
        try:
            value = float(v)
        except ValueError:
            raise Reject("unparseable_preference", repr(value)[:80])
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise Reject("unparseable_preference", repr(value)[:80])
    if pc["numeric_encoding"] == "winner_index":
        if value == 1:
            return "a", None
        if value == 2:
            return "b", None
        raise Reject("unparseable_preference", f"winner_index={value}")
    if value == 0:
        return "tie", 0
    first = (value < 0) == pc["numeric_negative_prefers_first"]
    return ("a" if first else "b"), abs(float(value))


def _pref_explicit(rec, f, pc, ex):
    cp, c = first_present(rec, f.get("chosen"), True)
    rp, r = first_present(rec, f.get("rejected"), True)
    if c is None or r is None:
        return None
    try:
        prompt_msgs = _prompt_for_pairs(rec, f, ex)
    except Reject:
        if isinstance(c, list) and len(c) > 1:  # TRL-style: prompt is the shared prefix of `chosen`
            prompt_msgs = _prompt_for_pairs({"prompt": c[:-1]}, {"prompt": ["prompt"]}, ex)
        else:
            raise
    return [{"prompt_msgs": prompt_msgs, "chosen": _resp_text(c), "rejected": _resp_text(r),
             "pair_meta": {"strategy": "explicit", "fields": [cp, rp]}}]


def _pref_pairwise(rec, f, pc, ex):
    found = None
    for a_key, b_key in f.get("response_pairs", []):
        _, a = first_present(rec, [a_key], True)
        _, b = first_present(rec, [b_key], True)
        if a is not None and b is not None:
            found = (a_key, b_key, a, b)
            break
    if found is None:
        return None
    ak, bk, a, b = found
    lp, lv = first_present(rec, f.get("preference"))
    if lv is None:
        raise Reject("pairwise_without_preference_label", f"{ak}/{bk}")
    winner, strength = _winner(lv, pc)
    if winner == "tie":
        raise Reject("preference_tie")
    if strength is not None and strength < pc["min_strength"]:
        raise Reject("preference_below_strength_threshold", str(strength))
    ta, tb = _resp_text(a), _resp_text(b)
    chosen, rejected = (ta, tb) if winner == "a" else (tb, ta)
    return [{"prompt_msgs": _prompt_for_pairs(rec, f, ex), "chosen": chosen, "rejected": rejected,
             "pair_meta": {"strategy": "pairwise", "label_field": lp, "label_raw": lv,
                           "strength": strength, "response_fields": [ak, bk]}}]


def _pref_ranked(rec, f, pc, ex):
    cp, cands = first_present(rec, f.get("candidates"))
    if not isinstance(cands, list) or len(cands) < 2 or not all(isinstance(c, dict) for c in cands):
        return None
    items = []
    for c in cands:
        _, t = first_present(c, f["candidate_text_keys"])
        _, s = first_present(c, f["score_keys"])
        _, rk = first_present(c, f["rank_keys"])
        items.append((t, s, rk))
    if any(t is None for t, _, _ in items):
        return None
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if all(num(s) for _, s, _ in items):
        vals, kind = [float(s) for _, s, _ in items], "score"
    elif all(num(rk) for _, _, rk in items):
        vals, kind = [-float(rk) for _, _, rk in items], "rank"   # lower rank = better
    else:
        raise Reject("ranked_candidates_without_scores_or_ranks", cp)
    best = max(range(len(vals)), key=vals.__getitem__)
    worst = min(range(len(vals)), key=vals.__getitem__)
    margin = vals[best] - vals[worst]
    if margin < pc["min_score_margin"]:
        raise Reject("no_score_margin", f"{margin}")
    return [{"prompt_msgs": _prompt_for_pairs(rec, f, ex), "chosen": _resp_text(items[best][0]),
             "rejected": _resp_text(items[worst][0]),
             "pair_meta": {"strategy": "ranked", "basis": kind, "margin": margin, "n_candidates": len(vals)}}]


_STRATEGIES = {"explicit": _pref_explicit, "pairwise": _pref_pairwise, "ranked": _pref_ranked}


def extract_preference(rec: Dict[str, Any], src: Dict[str, Any], ex: Dict[str, Any]) -> List[Dict[str, Any]]:
    f, pc = src["fields"], src["preference"]
    pairs = None
    for name in pc["strategies"]:
        pairs = _STRATEGIES[name](rec, f, pc, ex)   # None = structure absent; Reject = structure present but unusable
        if pairs is not None:
            break
    if pairs is None:
        blob = json.dumps(rec, default=str)[:20000]
        if _judge_like(blob, pc):
            raise Reject("genrm_judge_training_prompt", "judge template detected; not a preference pair")
        raise Reject("genrm_unrecognized_structure", "keys=" + ",".join(list(rec.keys())[:15]))
    meta = collect_meta(rec, src)
    for p in pairs:
        # guard: an extracted prompt that is itself a judge template means the 'pair' is judge data
        if _judge_like("\n".join(m["content"] for m in p["prompt_msgs"]), pc):
            raise Reject("genrm_judge_training_prompt", "extracted prompt is a judge template")
        p["meta"] = meta
    return pairs


# ----------------------------------------------------------------------------- RL
_NUM = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?|[-+]?\.\d+"
_NUMERIC_RE = re.compile(rf"^(?:{_NUM})$|^[-+]?\d+\s*/\s*\d+$|^[-+]?\\d?frac\{{\d+\}}\{{\d+\}}$")
_CHOICE_RE = re.compile(r"^\(?([A-Ha-h])\)?[.:]?$|^\\(?:text|textbf|mathrm)\{\(?[A-Ha-h]\)?\}$")
_WORDS_RE = re.compile(r"[A-Za-z]{3,}")
_MATH_HINT_RE = re.compile(r"[\\^_=<>+*/]|\d|\b(?:sqrt|pi|frac|sin|cos|tan|log|ln|infty)\b")


def clean_answer(ans: str) -> str:
    """Strip display wrappers only: \\[ \\], \\( \\), $...$/$$...$$, CRLF, outer whitespace."""
    s = ans.replace("\r\n", "\n").replace("\r", "\n").strip()
    for _ in range(3):
        before = s
        for lo, hi in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
            if len(s) >= len(lo) + len(hi) and s.startswith(lo) and s.endswith(hi):
                s = s[len(lo): len(s) - len(hi)].strip()
                break
        if s == before:
            break
    return s


def answer_kind(clean: str) -> str:
    """numeric | choice | set | expression | free_text (coarse; for routing reward functions)."""
    s = clean.strip()
    if not s:
        return "free_text"
    if _NUMERIC_RE.match(s):
        return "numeric"
    if _CHOICE_RE.match(s):
        return "choice"
    if (s[0] in "{[" and s[-1] in "}]") or s.startswith("\\{") or \
            ("," in s and len(s) <= 200 and all(_NUMERIC_RE.match(p.strip()) or len(p.strip()) <= 12
                                               for p in s.split(",")) and s.count(",") >= 1
             and not _WORDS_RE.search(re.sub(r"\\[A-Za-z]+", "", s))):
        return "set"
    words = _WORDS_RE.findall(re.sub(r"\\[A-Za-z]+(\{[^}]*\})?", "", s))
    if words and (len(s.split()) >= 2 or not _MATH_HINT_RE.search(s)) and \
            sum(len(w) for w in words) >= 0.5 * len(re.sub(r"\s", "", s)):
        return "free_text"
    return "expression"


def describe_answer(raw: str) -> Dict[str, Any]:
    c = clean_answer(raw)
    return {"expected_answer_clean": c, "expected_answer_kind": answer_kind(c)}


def _parse_json_fields(rec: Dict[str, Any], names: List[str]) -> Dict[str, Any]:
    out = dict(rec)
    for n in names or []:
        v = out.get(n)
        if isinstance(v, str) and v.strip()[:1] in "{[":
            try:
                out[n] = json.loads(v)
            except Exception:
                pass
    return out


def locate_tests(rec: Dict[str, Any], candidates: List[str]):
    p, v = first_present(rec, candidates)
    if v is not None:
        return p, v, "configured"
    empty = (None, "", [], {})
    for k, v in rec.items():
        if TEST_KEY_RE.search(k) and v not in empty:
            return k, v, "heuristic"
    for k, v in rec.items():
        if isinstance(v, dict):
            for k2, v2 in v.items():
                if TEST_KEY_RE.search(k2) and v2 not in empty:
                    return f"{k}.{k2}", v2, "heuristic"
    return None


def normalize_tests(raw: Any) -> Dict[str, Any]:
    """Describe tests without altering them. Unrecognised-but-non-empty tests are KEPT (flagged)."""
    was_json = False
    if raw in (None, "", [], {}):
        raise Reject("no_tests")
    if isinstance(raw, str):
        try:
            raw, was_json = json.loads(raw), True
        except Exception:
            if re.search(r"^\s*def test_\w*\s*\(", raw, re.M):      # KodCode-style pytest module
                n = len(re.findall(r"^\s*def test_\w*\s*\(", raw, re.M))
                return {"format": "pytest_module", "num_tests": n, "tests": raw, "was_json_string": False}
            return {"format": "opaque_string", "num_tests": None, "tests": raw, "was_json_string": False}
    info = {"was_json_string": was_json}
    if isinstance(raw, dict):
        probe = raw
        if "input_output" in raw:                       # APPS-style nested block
            inner = raw["input_output"]
            if isinstance(inner, str):
                try:
                    inner = json.loads(inner)
                except Exception:
                    inner = None
            probe = inner if isinstance(inner, dict) else raw
        ins, outs = probe.get("inputs"), probe.get("outputs")
        if isinstance(ins, list) and isinstance(outs, list):
            if len(ins) != len(outs):
                raise Reject("tests_io_length_mismatch", f"{len(ins)} vs {len(outs)}")
            if not ins:
                raise Reject("no_tests")
            return {**info, "format": "stdio_io_lists", "num_tests": len(ins), "tests": raw}
        return {**info, "format": "unrecognized_dict", "num_tests": None, "tests": raw}
    if isinstance(raw, list):
        if all(isinstance(t, dict) for t in raw):
            keys = set().union(*[t.keys() for t in raw])
            types = {t.get("type") for t in raw}
            if "function_call" in types:                 # DeepCoder/PrimeIntellect call-based cases
                fmt = "function_call_cases"
            elif keys & {"input", "stdin"} and keys & {"output", "expected_output", "stdout", "expected_stdout"}:
                fmt = "stdio_cases"
            elif keys & {"assert", "test", "test_code", "code"}:
                fmt = "code_snippets"
            else:
                fmt = "unrecognized_list"
        elif all(isinstance(t, str) for t in raw):
            fmt = "assert_list" if raw and all(t.strip().startswith("assert") for t in raw) else "string_list"
        else:
            fmt = "unrecognized_list"
        return {**info, "format": fmt, "num_tests": len(raw), "tests": raw}
    raise Reject("tests_unrecognized_type", type(raw).__name__)


# ----------------------------------------------------------------------------- RL placeholders
EXTERNAL_TEXT_PATHS = ["prompt", "problem", "question"]
# DAPO-Math-17k and Skywork-OR1-RL-Data keep the answer in reward_model.ground_truth.
EXTERNAL_ANSWER_PATHS = ["reward_model.ground_truth", "answer", "final_answer", "solution"]
EXTERNAL_COLUMNS = ["prompt", "problem", "question", "reward_model", "answer", "final_answer", "solution"]
ExternalRow = Tuple[Optional[str], Optional[str]]          # (problem text, answer)


def _parse_external_answer(v: Any) -> Optional[str]:
    """Skywork stores ground_truth as a JSON-encoded list ('["41"]'); unwrap single-element lists."""
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        if s[:1] == "[" and s[-1:] == "]":
            try:
                lst = json.loads(s)
            except Exception:
                lst = None
            if isinstance(lst, list):   # first element, as NVIDIA's fill_placeholders.py does
                lst = [x for x in lst if x not in (None, "")]
                return (str(lst[0]).strip() or None) if lst else None
        return s or None
    if isinstance(v, (list, tuple)):
        v = [x for x in v if x not in (None, "")]
        return (str(v[0]).strip() or None) if v else None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return str(v)
    return None


def external_fields(row: Dict[str, Any]) -> ExternalRow:
    """Raw external-dataset row -> (problem text, answer), either may be None."""
    _, v = first_present(row, EXTERNAL_TEXT_PATHS)
    if isinstance(v, (list, str)) and (isinstance(v, list) or v.strip().startswith("[")):
        msgs = normalize_messages(v)
    else:
        msgs = None
    if msgs:
        text = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), None)
    else:
        text = flatten_content(v) if v is not None else None
    answer = None
    for p in EXTERNAL_ANSWER_PATHS:
        answer = _parse_external_answer(get_path(row, p))
        if answer:
            break
    return (text if text and text.strip() else None), answer


class _LazyParquetRows:
    """Random access by row index into parquet files without loading them (row-group LRU cache).
    Used only when the external dataset is too large to hold in memory."""

    def __init__(self, paths: List[str], columns: Optional[List[str]] = None, cache_groups: int = 4):
        import pyarrow.parquet as pq
        self._files, self._columns, self._cache, self._cache_n = [], columns, {}, cache_groups
        start = 0
        for p in paths:
            pf = pq.ParquetFile(p)
            groups = []
            for g in range(pf.metadata.num_row_groups):
                n = pf.metadata.row_group(g).num_rows
                groups.append((start, start + n, g))
                start += n
            self._files.append((pf, groups))
        self._n = start

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int) -> ExternalRow:
        if not 0 <= i < self._n:
            raise IndexError(i)
        for fi, (pf, groups) in enumerate(self._files):
            for lo, hi, g in groups:
                if lo <= i < hi:
                    key = (fi, g)
                    if key not in self._cache:
                        if len(self._cache) >= self._cache_n:
                            self._cache.pop(next(iter(self._cache)))
                        self._cache[key] = pf.read_row_group(g, columns=self._columns).to_pylist()
                    return external_fields(self._cache[key][i - lo])
        raise IndexError(i)


def _split_files(files: List[str], split: str) -> List[str]:
    pq_files = sorted(f for f in files if f.lower().endswith(".parquet"))
    s = split.lower()
    hit = [f for f in pq_files
           if f.rsplit("/", 1)[-1].lower().startswith((f"{s}-", f"{s}_", f"{s}."))
           or f"/{s}/" in "/" + f.lower()]
    if hit:
        return hit
    return pq_files if s == "train" else []


def load_external_table(name: str, split: str, token: Optional[str], revision: Optional[str] = None,
                        max_memory_mb: int = 8000, log=None) -> Tuple[Any, Dict[str, Any]]:
    """Load an external dataset ONCE as a row-index -> (text, answer) table.

    Eager (default): parquet files are downloaded (resumable, retried), read in batches, and reduced to
    (text, answer) tuples. Identical tuples are shared, so DAPO-Math-17k (1.79M rows, ~17k distinct
    problems repeated) costs one list of 1.79M references plus the distinct strings.
    Lazy: if the parquet files exceed `max_memory_mb`, rows are read per row group on demand.
    """
    from huggingface_hub import HfApi, hf_hub_download

    from .hf_io import license_flags, read_card_license
    from .netretry import with_retry

    api = HfApi(token=token)
    info = with_retry(lambda: api.dataset_info(name, revision=revision, files_metadata=True),
                      f"dataset_info {name}", log=log)
    lic, lic_name = read_card_license(info)
    sizes = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
    files = _split_files(list(sizes), split)
    meta = {"dataset": name, "split": split, "revision": info.sha, "license": lic or "unknown",
            "license_name": lic_name, "license_flags": license_flags(lic or "unknown"), "files": files}
    if not files:
        raise FileNotFoundError(f"no parquet files for split `{split}` in {name}")
    paths = [with_retry(lambda f=f: hf_hub_download(name, f, repo_type="dataset", revision=info.sha, token=token),
                        f"download {name}/{f}", log=log) for f in files]
    import pyarrow.parquet as pq
    total_mb = sum(sizes.get(f, 0) for f in files) / 1e6
    cols = [c for c in EXTERNAL_COLUMNS if c in pq.ParquetFile(paths[0]).schema_arrow.names]
    if total_mb > max_memory_mb:
        meta["mode"] = "lazy_row_groups"
        return _LazyParquetRows(paths, cols), meta
    rows: List[ExternalRow] = []
    intern: Dict[ExternalRow, ExternalRow] = {}
    for p in paths:
        for batch in pq.ParquetFile(p).iter_batches(batch_size=20_000, columns=cols):
            for r in batch.to_pylist():
                t = external_fields(r)
                rows.append(intern.setdefault(t, t))
    meta["mode"] = "in_memory"
    meta["rows"], meta["distinct_rows"] = len(rows), len(intern)
    return rows, meta


class PlaceholderResolver:
    """Resolves RL-Math-v2 `_hf_question_placeholder` dicts by row-index lookup into the external dataset
    (loaded once per run, see load_external_table). Mirrors NVIDIA's fill_placeholders.py (shipped with the dataset):
         mode "exact"     -> prefix + bare question + suffix   (literal original text)
         mode "canonical" -> lead + bare question + trail      (NVIDIA scaffolding around the public text)
    where the bare DAPO question has DAPO's own instruction wrapper removed (placeholder_strip_patterns).

    `loader(dataset, split) -> (table, meta)` is injectable for tests; `table[row]` must return
    (text, answer). Resolved rows stay flagged needs_manual_check in provenance."""

    def __init__(self, token: Optional[str] = None, loader=None, max_memory_mb: int = 8000, log=None):
        self.token = token
        self._loader = loader or (lambda d, s: load_external_table(d, s, token, max_memory_mb=max_memory_mb, log=log))
        self._tables: Dict[Tuple[str, str], Any] = {}
        self._failed: Dict[Tuple[str, str], str] = {}
        self.datasets: Dict[str, Dict[str, Any]] = {}      # per external dataset: license, revision, counts
        self.last_info: Dict[str, Any] = {}

    def _table(self, name: str, split: str):
        key = (name, split)
        if key in self._failed:
            raise Reject("placeholder_dataset_unavailable", self._failed[key])
        if key not in self._tables:
            try:
                table, meta = self._loader(name, split)
            except Reject:
                raise
            except Exception as e:     # remembered, so a missing dataset is not re-fetched per row
                self._failed[key] = f"{name}/{split}: {type(e).__name__}: {str(e)[:200]}"
                raise Reject("placeholder_dataset_unavailable", self._failed[key])
            self._tables[key] = table
            d = self.datasets.setdefault(name, {"splits": {}, "rows_resolved": 0})
            d["splits"][split] = {k: v for k, v in (meta or {}).items() if k not in ("dataset", "split", "files")}
            for k in ("revision", "license", "license_name", "license_flags"):
                if meta and k in meta:
                    d[k] = meta[k]
        return self._tables[key]

    def resolve(self, ph: Any, strip_patterns: Optional[List[str]] = None) -> Tuple[str, Optional[str]]:
        """-> (prompt_text, answer). Answer is None if the external row has none."""
        if isinstance(ph, str):
            try:
                ph = json.loads(ph)
            except Exception:
                raise Reject("unresolved_hf_placeholder", "unparseable placeholder string")
        if not isinstance(ph, dict):
            raise Reject("unresolved_hf_placeholder", type(ph).__name__)
        mode = ph.get("mode") or "exact"
        if mode not in ("exact", "canonical"):
            raise Reject("placeholder_mode_unsupported", str(mode))
        name, split, row = ph.get("dataset"), ph.get("split") or "train", ph.get("row")
        if not name:
            raise Reject("unresolved_hf_placeholder", "placeholder without dataset")
        table = self._table(name, split)
        if isinstance(row, str) and row.isdigit():
            row = int(row)
        try:
            if not isinstance(row, int) or isinstance(row, bool) or row < 0:
                raise IndexError(row)
            text, answer = table[row]
        except (IndexError, KeyError):
            raise Reject("placeholder_row_out_of_range", f"{name}/{split}[{row}] of {len(table)}")
        if not text or not text.strip():
            raise Reject("placeholder_empty_source_text", f"{name}/{split}[{row}]")
        info: Dict[str, Any] = {}
        for pat in strip_patterns or []:
            new = re.sub(pat, "", text)
            if new != text:
                info.setdefault("external_instructions_stripped", []).append(pat)
                text = new
        text = text.strip()
        has_boxed = "\\boxed" in text
        pieces = []
        for k in (("lead", None, "trail") if mode == "canonical" else ("prefix", None, "suffix")):
            if k is None:
                pieces.append(text)
                continue
            v = ph.get(k)
            if not isinstance(v, str) or not v:
                continue
            if has_boxed and "\\boxed" in v:   # external prompt already asks for \boxed: don't wrap twice
                info.setdefault("wrapper_skipped", []).append(k)
                continue
            pieces.append(v)
        self.datasets[name]["rows_resolved"] += 1
        self.last_info = info
        return "".join(pieces), answer


# ----------------------------------------------------------------------------- RL tool-call (SWE agent steps)
def render_items_text(items: List[Dict[str, Any]]) -> str:
    """Text rendering of Responses-API input items, used ONLY for filters/classification/dedup.
    The record keeps the items themselves."""
    parts = []
    for it in items:
        if not isinstance(it, dict):
            parts.append(str(it))
            continue
        t = it.get("type")
        if "role" in it and t in (None, "message"):
            parts.append(f"[{it['role']}]\n{flatten_content(it.get('content'))}")
        elif t == "function_call":
            parts.append(f"[function_call {it.get('name')}]\n{it.get('arguments') or ''}")
        elif t == "function_call_output":
            parts.append(f"[function_call_output]\n{flatten_content(it.get('output'))}")
        else:
            parts.append(f"[{t or 'item'}]\n{json.dumps(it, ensure_ascii=False, default=str)}")
    return "\n\n".join(parts)


def _tool_name(t: Any) -> Optional[str]:
    if not isinstance(t, dict):
        return None
    return t.get("name") or (t.get("function") or {}).get("name")


def extract_tool_call_rl(rec: Dict[str, Any], src: Dict[str, Any], id_path: Optional[str]) -> Dict[str, Any]:
    """Single-step tool-use RL (e.g. Nemotron-RL-Agentic-SWE-Pivot-v1): the prompt is an agent trajectory
    (Responses-API items: messages, function_call, function_call_output) plus tool schemas; the target is
    the next tool call (`expected_action`). Items are kept verbatim, nothing is flattened or dropped."""
    f = src["fields"]
    consumed: List[Optional[str]] = [id_path]
    ip, items = first_present(rec, f.get("prompt_messages"))
    if not isinstance(items, list) or not items:
        raise Reject("empty_prompt")
    if not any(isinstance(i, dict) and i.get("role") == "user" and flatten_content(i.get("content")).strip() for i in items):
        raise Reject("no_user_turn")
    tp, tools = first_present(rec, f.get("tool_schemas"))
    if not isinstance(tools, list) or not tools:
        raise Reject("no_tool_schemas")
    ap, action = first_present(rec, f.get("expected_action"))
    if isinstance(action, str):
        try:
            action = json.loads(action)
        except Exception:
            raise Reject("unparseable_expected_action")
    if not isinstance(action, dict) or not action.get("name"):
        raise Reject("no_expected_action")
    names = [n for n in map(_tool_name, tools) if n]
    if action["name"] not in names:
        raise Reject("expected_tool_not_in_tools", f"{action['name']} not in {names}")
    consumed += [ip, tp, ap]
    args_raw = action.get("arguments")
    vmeta: Dict[str, Any] = {"schema_version": "1", "expected_action": action, "tools": tools,
                             "tool_names": names, "expected_tool": action["name"]}
    if isinstance(args_raw, str):
        try:
            vmeta["expected_arguments"], vmeta["arguments_json_valid"] = json.loads(args_raw), True
        except Exception:
            vmeta["arguments_json_valid"] = False
    elif isinstance(args_raw, dict):
        vmeta["expected_arguments"], vmeta["arguments_json_valid"] = args_raw, True
    named = {}
    for name, cands in (f.get("verifier_named") or {}).items():
        p, v = first_present(rec, cands)
        if v is not None:
            named[name] = v
            consumed.append(p)
    if named:
        vmeta["named"] = named
    extras = rec
    for p in consumed:
        if p:
            extras = remove_path(extras, p)
    vmeta["extra_fields"] = extras
    return {"structured_prompt": True, "prompt_items": items, "prompt_text": render_items_text(items),
            "prompt_msgs": None, "verifier_type": "tool_call_match", "verifier_metadata": vmeta,
            "meta": collect_meta(rec, src), "prompt_source": "responses_input_items", "placeholder": None,
            "placeholder_resolution": {}, "answer_source": None, "raw_question": None}


def extract_rl(rec: Dict[str, Any], src: Dict[str, Any], ex: Dict[str, Any],
               id_path: Optional[str], resolver: Optional[PlaceholderResolver]) -> Dict[str, Any]:
    f = src["fields"]
    rec = _parse_json_fields(rec, f.get("json_fields"))
    if src["verifier_type"] == "tool_call_match":
        return extract_tool_call_rl(rec, src, id_path)
    consumed: List[Optional[str]] = [id_path]
    mp, raw = first_present(rec, f.get("prompt_messages"), allow_empty=True)
    msgs = normalize_messages(raw) if raw is not None else None
    qp, q = first_present(rec, f.get("question"))
    php, ph = first_present(rec, f.get("placeholder"))
    prompt_source, ph_info, ext_answer, resolve_info = "messages", None, None, {}
    has_user_text = bool(msgs) and any(m["role"] == "user" and m["content"].strip() for m in msgs)

    if has_user_text:
        consumed += [mp, qp]            # `question` is the raw problem text, already inside the prompt
    elif ph is not None:
        # A placeholder row is never an `empty_prompt`: it is resolved, or rejected as unresolved.
        if not (ex["resolve_hf_placeholders"] and resolver is not None):
            raise Reject("unresolved_hf_placeholder", short(json.dumps(ph, default=str), 160))
        text, ext_answer = resolver.resolve(ph, src.get("placeholder_strip_patterns"))
        resolve_info = dict(resolver.last_info)
        msgs = [{"role": "user", "content": text}]
        prompt_source, ph_info = "hf_placeholder_resolved", ph
        consumed += [mp, php, qp]
    elif isinstance(q, str) and q.strip():
        msgs, prompt_source = [{"role": "user", "content": q}], "question_field"
        consumed += [mp, qp]
    else:
        raise Reject("empty_prompt")

    vt = src["verifier_type"]
    vmeta: Dict[str, Any] = {"schema_version": "1"}
    answer_source = None
    if vt == "math_answer":
        ep, ea = first_present(rec, f.get("expected_answer"))
        answer_source = "row"
        if ea is None and ext_answer:
            ea, ep, answer_source = ext_answer, None, "external_placeholder"
        if ea is None:
            raise Reject("no_expected_answer", "row and external dataset have no answer" if ph_info else "")
        consumed.append(ep)
        vmeta["expected_answer"] = ea if isinstance(ea, str) else str(ea)
        vmeta.update(describe_answer(vmeta["expected_answer"]))
        vmeta["expected_answer_type"] = type(ea).__name__
        vmeta["expected_answer_path"] = ep or "external:" + ",".join(EXTERNAL_ANSWER_PATHS)
        vmeta["answer_format"] = "boxed" if any("\\boxed" in m["content"] for m in msgs) else "unspecified"
    else:
        found = locate_tests(rec, f.get("tests"))
        if found is None:
            raise Reject("no_tests")
        tp, traw, how = found
        info = normalize_tests(traw)
        consumed.append(tp)
        vmeta.update({"tests": info["tests"], "tests_format": info["format"], "num_tests": info["num_tests"],
                      "tests_path": tp, "tests_located_via": how, "tests_was_json_string": info["was_json_string"]})
    named = {}
    for name, cands in (f.get("verifier_named") or {}).items():
        p, v = first_present(rec, cands)
        if v is not None:
            named[name] = v
            consumed.append(p)
    if named:
        vmeta["named"] = named

    extras = rec
    for p in consumed:
        if p:
            extras = remove_path(extras, p)
    vmeta["extra_fields"] = extras      # nothing verifier-related is silently discarded

    return {"prompt_msgs": msgs, "verifier_type": vt, "verifier_metadata": vmeta, "meta": collect_meta(rec, src),
            "prompt_source": prompt_source, "placeholder": ph_info, "placeholder_resolution": resolve_info,
            "answer_source": answer_source, "raw_question": q if isinstance(q, str) else None}
