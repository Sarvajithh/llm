"""Dataset inspection: sample rows, report real field names/types, test configured mappings.

Run this BEFORE trusting any mapping in the YAML:
    python -m nemotron_prep.cli inspect -c configs/default.yaml --n 200
Outputs schemas/<source>.json and schemas/<source>.md. Nothing here modifies the config.
"""
from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterator, List, Tuple

from .hf_io import iter_rows, resolve_source_meta
from .utils import get_path, json_default, short, _MISSING


def type_sig(v: Any, depth: int = 0, max_depth: int = 3) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        s = v.strip()
        if s[:1] in "{[" and len(s) < 200_000:
            try:
                return f"str(json:{type_sig(json.loads(s), depth + 1, max_depth)})"
            except Exception:
                pass
        return "str"
    if isinstance(v, list):
        if not v:
            return "list[]"
        return "list[" + "|".join(sorted({type_sig(x, depth + 1, max_depth) for x in v[:5]})) + "]"
    if isinstance(v, dict):
        if depth >= max_depth:
            return "dict{...}"
        return "dict{" + ",".join(f"{k}:{type_sig(x, depth + 1, max_depth)}" for k, x in list(v.items())[:30]) + "}"
    return type(v).__name__


def flatten_paths(obj: Dict[str, Any], prefix: str = "", depth: int = 0, max_depth: int = 2) -> Iterator[Tuple[str, Any]]:
    for k, v in obj.items():
        p = f"{prefix}.{k}" if prefix else str(k)
        yield p, v
        if depth + 1 < max_depth and isinstance(v, dict):
            yield from flatten_paths(v, p, depth + 1, max_depth)


def _coverage(rows: List[Dict[str, Any]], cands: List[Any]) -> Dict[str, float]:
    out = {}
    n = max(len(rows), 1)
    for c in cands:
        paths = c if isinstance(c, list) else [c]   # response_pairs: all members must exist
        hit = sum(1 for r, _ in rows if all(get_path(r, p, _MISSING) not in (_MISSING, None) for p in paths))
        out["+".join(paths)] = round(hit / n, 3)
    return out


def inspect_source(src: Dict[str, Any], cfg: Dict[str, Any], token, n: int = 200) -> Dict[str, Any]:
    run = cfg["run"]
    meta = resolve_source_meta(src, token)
    errors: List[str] = []
    rows = list(iter_rows(src, run, meta, token, n, lambda w, e: errors.append(f"{w}: {type(e).__name__}: {e}")))

    stat: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"present": 0, "nonempty": 0, "types": Counter(), "example": None})
    keysets: Counter = Counter()
    for row, rc in rows:
        keysets[(rc["file"] or rc["split"] or "", tuple(sorted(row.keys())))] += 1
        for p, v in flatten_paths(row):
            s = stat[p]
            s["present"] += 1
            if v not in (None, "", [], {}):
                s["nonempty"] += 1
                if s["example"] is None:
                    s["example"] = short(json.dumps(v, ensure_ascii=False, default=json_default), 200)
            s["types"][type_sig(v)] += 1

    fields = {p: {"present_frac": round(s["present"] / max(len(rows), 1), 3),
                  "nonempty_frac": round(s["nonempty"] / max(len(rows), 1), 3),
                  "types": dict(s["types"].most_common(3)), "example": s["example"]}
              for p, s in sorted(stat.items())}

    resolution = {g: _coverage(rows, c) for g, c in src["fields"].items() if isinstance(c, list)}
    warnings: List[str] = list(errors)
    best = lambda g: max(resolution.get(g, {"": 0}).values(), default=0)

    if not rows:
        warnings.append("no rows could be read (see load errors; try load_mode: per_file)")
    elif src["role"] == "sft":
        if best("messages") == 0 and not (best("prompt") > 0 and best("response") > 0):
            warnings.append("SFT: neither a messages field nor a prompt+response pair resolves -> every row will be rejected as schema_unresolved")
    elif src["role"] == "rl":
        if best("prompt_messages") == 0 and best("question") == 0:
            warnings.append("RL: no prompt field resolves")
        if src["verifier_type"] == "math_answer" and best("expected_answer") == 0:
            warnings.append("RL math: expected_answer does not resolve")
        if src["verifier_type"] == "unit_tests" and best("tests") == 0:
            warnings.append("RL coding: no configured tests path resolves; extraction falls back to a key-name heuristic")
        if best("placeholder") > 0:
            warnings.append("RL: rows carry an external-dataset placeholder; prompt text may be empty (see resolve_hf_placeholders)")
    elif src["role"] == "preference":
        pc = src["preference"]
        judge_re = [re.compile(m) for m in pc["judge_markers"]]
        judge = sum(1 for r, _ in rows if any(rx.search(json.dumps(r, default=json_default)[:20000]) for rx in judge_re))
        explicit = best("chosen") > 0 and best("rejected") > 0
        pairwise = best("response_pairs") > 0 and best("preference") > 0
        ranked = best("candidates") > 0
        structure = {"explicit_chosen_rejected": explicit, "pairwise_with_label": pairwise, "ranked_candidates": ranked,
                     "judge_template_fraction": round(judge / max(len(rows), 1), 3)}
        resolution["_preference_structure"] = structure
        if not (explicit or pairwise or ranked):
            warnings.append("PREFERENCE: no reliable pair structure detected. Rows will be rejected "
                            "(genrm_judge_training_prompt / genrm_unrecognized_structure). Do not force pairs out of judge prompts.")
        if judge / max(len(rows), 1) > 0.3:
            warnings.append("PREFERENCE: >30% of sampled rows look like judge-training prompts")

    report = {"source": src["name"], "hf_id": src["hf_id"], "role": src["role"], "meta": meta.as_dict(),
              "rows_sampled": len(rows), "key_set_variants": [{"where": w, "keys": list(k), "count": c} for (w, k), c in keysets.most_common(10)],
              "fields": fields, "mapping_coverage": resolution, "warnings": warnings}
    return report


def write_schema_report(report: Dict[str, Any], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, report["source"])
    with open(base + ".json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False, default=json_default)
    lines = [f"# {report['source']} (`{report['hf_id']}`)", "",
             f"- role: {report['role']}  - rows sampled: {report['rows_sampled']}",
             f"- revision: `{report['meta']['revision']}`  - license: `{report['meta']['license']}` ({report['meta']['license_source']})",
             f"- license flags: {report['meta']['license_flags'] or 'none'}", ""]
    if report["warnings"]:
        lines += ["## Warnings", *[f"- {w}" for w in report["warnings"]], ""]
    lines += ["## Fields", "", "| path | present | non-empty | type | example |", "|---|---|---|---|---|"]
    for p, f in report["fields"].items():
        t = next(iter(f["types"]), "")
        lines.append(f"| `{p}` | {f['present_frac']} | {f['nonempty_frac']} | `{short(t, 60)}` | {short((f['example'] or '').replace('|', '/'), 60)} |")
    lines += ["", "## Mapping coverage (fraction of sampled rows where each candidate exists)", ""]
    for g, c in report["mapping_coverage"].items():
        lines.append(f"- **{g}**: {c}")
    with open(base + ".md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
