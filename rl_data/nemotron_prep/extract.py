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
REF_RE = re.compile(r"\b(above|previous|earlier|that|this|those|these|it|them|same|again|continue|"
                    r"instead|also|now|the code|the function|the error|the answer)\b", re.I)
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


def _from_messages(msgs: List[Dict[str, Any]], ex: Dict[str, Any]) -> Dict[str, Any]:
    if not ex["allow_tool_trajectories"] and any(m["role"] == "tool" or m.get("tool_calls") for m in msgs):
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
        out = _from_messages(msgs, ex)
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
        out = _from_messages(pm + [final], ex)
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
            if keys & {"input", "stdin"} and keys & {"output", "expected_output", "stdout", "expected_stdout"}:
                fmt = "stdio_cases"
            elif keys & {"assert", "test", "test_code", "code"}:
                fmt = "code_snippets"
            else:
                fmt = "unrecognized_list"
        elif all(isinstance(t, str) for t in raw):
            fmt = "string_list"
        else:
            fmt = "unrecognized_list"
        return {**info, "format": fmt, "num_tests": len(raw), "tests": raw}
    raise Reject("tests_unrecognized_type", type(raw).__name__)


class PlaceholderResolver:
    """EXPERIMENTAL. Resolves {'mode':'exact','dataset','split','row','prefix','suffix'} placeholders by
    random access into the external dataset. Semantics of prefix/suffix vs. the external prompt's own
    instructions are unverified, so resolved rows are flagged in provenance."""

    def __init__(self, token: Optional[str]):
        self.token, self._cache = token, {}

    def resolve(self, ph: Any) -> str:
        if isinstance(ph, str):
            try:
                ph = json.loads(ph)
            except Exception:
                raise Reject("unresolved_hf_placeholder", "unparseable placeholder string")
        if not isinstance(ph, dict):
            raise Reject("unresolved_hf_placeholder", type(ph).__name__)
        if ph.get("mode", "exact") != "exact":
            raise Reject("placeholder_mode_unsupported", str(ph.get("mode")))
        name, split, row = ph.get("dataset"), ph.get("split", "train"), ph.get("row")
        key = (name, split)
        if key not in self._cache:
            try:
                from datasets import load_dataset
                self._cache[key] = load_dataset(name, split=split, token=self.token)
            except Exception as e:
                raise Reject("placeholder_dataset_unavailable", f"{name}/{split}: {type(e).__name__}")
        ds = self._cache[key]
        if not isinstance(row, int) or not 0 <= row < len(ds):
            raise Reject("placeholder_row_out_of_range", str(row))
        _, v = first_present(ds[row], ["prompt", "problem", "question"])
        msgs = normalize_messages(v) if isinstance(v, list) else None
        text = next((m["content"] for m in reversed(msgs or []) if m["role"] == "user"), None) if msgs else flatten_content(v)
        if not text or not text.strip():
            raise Reject("placeholder_empty_source_text")
        return f"{ph.get('prefix') or ''}{text}{ph.get('suffix') or ''}"


def extract_rl(rec: Dict[str, Any], src: Dict[str, Any], ex: Dict[str, Any],
               id_path: Optional[str], resolver: Optional[PlaceholderResolver]) -> Dict[str, Any]:
    f = src["fields"]
    rec = _parse_json_fields(rec, f.get("json_fields"))
    consumed: List[Optional[str]] = [id_path]
    mp, raw = first_present(rec, f.get("prompt_messages"), allow_empty=True)
    msgs = normalize_messages(raw) if raw is not None else None
    qp, q = first_present(rec, f.get("question"))
    prompt_source, ph_info = "messages", None
    has_user_text = bool(msgs) and any(m["role"] == "user" and m["content"].strip() for m in msgs)

    if has_user_text:
        consumed += [mp, qp]            # `question` is the raw problem text, already inside the prompt
    else:
        php, ph = first_present(rec, f.get("placeholder"))
        if ph is not None:
            if ex["resolve_hf_placeholders"] and resolver is not None:
                msgs = [{"role": "user", "content": resolver.resolve(ph)}]
                prompt_source, ph_info = "hf_placeholder_resolved", ph
                consumed += [mp, php]
            else:
                raise Reject("unresolved_hf_placeholder", short(json.dumps(ph, default=str), 160))
        elif isinstance(q, str) and q.strip():
            msgs, prompt_source = [{"role": "user", "content": q}], "question_field"
            consumed += [mp, qp]
        else:
            raise Reject("empty_prompt")

    vt = src["verifier_type"]
    vmeta: Dict[str, Any] = {"schema_version": "1"}
    if vt == "math_answer":
        ep, ea = first_present(rec, f.get("expected_answer"))
        if ea is None:
            raise Reject("no_expected_answer")
        consumed.append(ep)
        vmeta["expected_answer"] = ea if isinstance(ea, str) else str(ea)
        vmeta["expected_answer_type"] = type(ea).__name__
        vmeta["expected_answer_path"] = ep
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
            "prompt_source": prompt_source, "placeholder": ph_info, "raw_question": q if isinstance(q, str) else None}
