"""Schema + invariant validation, used inline (per record) and as a standalone post-run audit.

Structural guarantees checked here
  * DPO records come from role=preference sources only and have chosen != rejected.
  * GRPO records come from role=rl sources only, carry a real verifier payload, and math_answer <-> mathematics.
    tool_call_match records need an expected_action (tool name + arguments) and the tool schemas.
    => SFT-only data (e.g. CUDA SFT) can never validate as GRPO.
  * dpo_pending records are explicitly marked requires_preference_generation.
"""
from __future__ import annotations

import glob
import gzip
import json
import os
from collections import Counter
from typing import Any, Dict, List

from .config import DOMAINS, VERIFIER_TYPES

STAGES = ("dpo", "grpo", "dpo_pending")
REQUIRED = {
    "dpo": ["prompt", "chosen", "rejected", "domain", "subdomain", "source", "license"],
    "grpo": ["prompt", "domain", "subdomain", "verifier_type", "verifier_metadata", "source", "license"],
    "dpo_pending": ["prompt", "response", "domain", "subdomain", "source", "license", "status"],
}
PENDING_STATUS = "requires_preference_generation"


def _nonempty(v: Any) -> bool:
    if isinstance(v, str):
        return bool(v.strip())
    return bool(v)


def validate_record(stage: str, rec: Dict[str, Any]) -> List[str]:
    probs: List[str] = []
    for k in REQUIRED[stage]:
        if k not in rec:
            probs.append(f"missing_{k}")
        elif not _nonempty(rec[k]):
            probs.append(f"empty_{k}")
    if probs:
        return probs
    if rec["domain"] not in DOMAINS:
        probs.append("bad_domain")
    prov = rec.get("provenance") or {}
    if not isinstance(prov, dict) or not prov.get("source_dataset"):
        probs.append("missing_provenance_source_dataset")
    role = prov.get("source_role")
    if stage == "dpo":
        if role != "preference":
            probs.append("dpo_from_non_preference_source")
        if rec["chosen"].strip() == rec["rejected"].strip():
            probs.append("chosen_equals_rejected")
        if not prov.get("pair_strategy"):
            probs.append("missing_pair_strategy")
    elif stage == "grpo":
        if role != "rl":
            probs.append("grpo_from_non_rl_source")
        vt, vm = rec["verifier_type"], rec["verifier_metadata"]
        if vt not in VERIFIER_TYPES:
            probs.append("bad_verifier_type")
        elif not isinstance(vm, dict):
            probs.append("verifier_metadata_not_dict")
        elif vt == "math_answer":
            if not _nonempty(vm.get("expected_answer")):
                probs.append("math_without_expected_answer")
            if rec["domain"] != "mathematics":
                probs.append("math_answer_outside_mathematics")
        elif vt == "tool_call_match":
            ea = vm.get("expected_action")
            if not isinstance(ea, dict) or not _nonempty(ea.get("name")):
                probs.append("tool_call_without_expected_action")
            if not _nonempty(vm.get("tools")):
                probs.append("tool_call_without_tools")
            if rec["domain"] == "mathematics":
                probs.append("tool_call_in_mathematics")
        elif vt == "unit_tests":
            if not _nonempty(vm.get("tests")):
                probs.append("unit_tests_without_tests")
            if rec["domain"] == "mathematics":
                probs.append("unit_tests_in_mathematics")
    else:
        if role != "sft":
            probs.append("pending_from_non_sft_source")
        if rec["status"] != PENDING_STATUS:
            probs.append("bad_pending_status")
    return probs


def _read_file(path: str):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        for row in pq.read_table(path).to_pylist():
            for k in ("verifier_metadata", "provenance", "prompt"):
                v = row.get(k)
                if isinstance(v, str) and v[:2] in ('{"', "[{", "{}"):
                    try:
                        row[k] = json.loads(v)
                    except Exception:
                        pass
            yield row
    else:
        op = gzip.open if path.endswith(".gz") else open
        with op(path, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def validate_output_dir(root: str, max_examples: int = 20) -> Dict[str, Any]:
    """Re-read written output and re-check every record plus stage/domain directory consistency."""
    counts, problems, examples = Counter(), Counter(), []
    for stage in STAGES:
        for path in sorted(glob.glob(os.path.join(root, stage, "*", "part-*"))):
            domain_dir = os.path.basename(os.path.dirname(path))
            for i, rec in enumerate(_read_file(path)):
                counts[stage] += 1
                ps = validate_record(stage, rec)
                if rec.get("domain") != domain_dir:
                    ps.append("domain_dir_mismatch")
                for p in ps:
                    problems[(stage, p)] += 1
                if ps and len(examples) < max_examples:
                    examples.append({"file": path, "row": i, "problems": ps})
    load_problems = _report_load_problems(root)
    return {"records": dict(counts), "problems": {f"{s}|{p}": n for (s, p), n in problems.items()},
            "examples": examples, "load_problems": load_problems, "ok": not problems and not load_problems}


def _report_load_problems(root: str) -> List[str]:
    """A run whose report.json lists load errors or failed files is incomplete, even if every record is valid."""
    path = os.path.join(root, "report.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as fh:
            rep = json.load(fh)
    except Exception as e:
        return [f"report.json unreadable: {type(e).__name__}"]
    out = [f"{s}: {e}" for s, v in (rep.get("sources") or {}).items() for e in (v.get("load_errors") or [])]
    seen = set(out)
    for f in rep.get("files_failed") or []:
        msg = f"{f.get('source')}: {f.get('file')}: {f.get('error')}"
        if not any(m.startswith(f"{f.get('source')}: {f.get('file')}:") for m in seen):
            out.append(msg)
    return out
