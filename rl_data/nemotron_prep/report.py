"""Run statistics and the summary report (report.json + report.md)."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

from .utils import json_default


def _k(t) -> str:
    return "|".join(map(str, t)) if isinstance(t, tuple) else str(t)


class Stats:
    def __init__(self) -> None:
        self.read: Counter = Counter()             # source
        self.extracted: Counter = Counter()        # source -> candidates produced by extraction
        self.accepted: Counter = Counter()         # (source, stage)
        self.rejected: Counter = Counter()         # (source, stage, reason)
        self.domains: Counter = Counter()          # (stage, domain, subdomain)
        self.licenses: Counter = Counter()         # (stage, source, license)
        self.license_flags: Counter = Counter()    # (stage, source, flag)
        self.verifier_types: Counter = Counter()   # (domain, verifier_type, tests_format)
        self.dup_conflicts: Counter = Counter()    # source: same prompt, different verifier payload
        self.load_errors: Dict[str, List[str]] = defaultdict(list)
        self.source_meta: Dict[str, Dict[str, Any]] = {}
        self.warnings: List[str] = []

    def to_dict(self) -> Dict[str, Any]:
        rej_by_src = Counter()
        for (s, _st, _r), n in self.rejected.items():
            rej_by_src[s] += n
        return {
            "sources": {s: {"read": self.read[s], "extracted_candidates": self.extracted[s],
                            "accepted": {st: n for (s2, st), n in self.accepted.items() if s2 == s},
                            "rejected_total": rej_by_src[s], "meta": self.source_meta.get(s, {}),
                            "load_errors": self.load_errors.get(s, [])}
                        for s in sorted(set(self.read) | set(self.source_meta))},
            "rejections": {_k(k): n for k, n in sorted(self.rejected.items())},
            "domain_distribution": {_k(k): n for k, n in sorted(self.domains.items())},
            "license_distribution": {_k(k): n for k, n in sorted(self.licenses.items())},
            "license_flags": {_k(k): n for k, n in sorted(self.license_flags.items())},
            "verifier_types": {_k(k): n for k, n in sorted(self.verifier_types.items())},
            "duplicate_prompt_verifier_conflicts": dict(self.dup_conflicts),
            "warnings": self.warnings,
        }

    def write(self, out: Path) -> None:
        d = self.to_dict()
        (out / "report.json").write_text(json.dumps(d, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
        (out / "report.md").write_text(self.render_markdown(d), encoding="utf-8")

    def render_markdown(self, d: Dict[str, Any]) -> str:
        L: List[str] = ["# Preprocessing report", ""]
        L += ["## Per-source counts", "", "| source | read | candidates | accepted (by stage) | rejected | load errors |", "|---|---|---|---|---|---|"]
        for s, v in d["sources"].items():
            L.append(f"| {s} | {v['read']} | {v['extracted_candidates']} | {v['accepted'] or '-'} | {v['rejected_total']} | {len(v['load_errors'])} |")
        errs = [(s, e) for s, v in d["sources"].items() for e in v["load_errors"]]
        if errs:
            L += ["", "### Load errors (try `load_mode: per_file` for schema CastErrors)", *[f"- **{s}**: {e}" for s, e in errs[:50]]]
        L += ["", "## Rejection reasons", "", "| source | stage | reason | count |", "|---|---|---|---|"]
        for k, n in sorted(d["rejections"].items(), key=lambda kv: -kv[1]):
            s, st, r = k.split("|", 2)
            L.append(f"| {s} | {st} | `{r}` | {n} |")
        L += ["", "## Domain distribution", "", "| stage | domain | subdomain | count |", "|---|---|---|---|"]
        for k, n in d["domain_distribution"].items():
            L.append("| " + " | ".join(k.split("|")) + f" | {n} |")
        L += ["", "## Source / license distribution (accepted records)", "", "| stage | source | license | count |", "|---|---|---|---|"]
        for k, n in d["license_distribution"].items():
            L.append("| " + " | ".join(k.split("|", 2)) + f" | {n} |")
        L += ["", "### Source license resolution", "", "| source | revision | license | resolved from | flags |", "|---|---|---|---|---|"]
        for s, v in d["sources"].items():
            m = v["meta"]
            if m:
                L.append(f"| {s} | `{str(m.get('revision'))[:10]}` | {m.get('license')} | {m.get('license_source')} | {m.get('license_flags') or '-'} |")
        if d["license_flags"]:
            L += ["", "### License flags on emitted records (review before redistribution/training)", ""]
            L += [f"- `{k}`: {n}" for k, n in d["license_flags"].items()]
        if d["verifier_types"]:
            L += ["", "## GRPO verifier types", "", "| domain | verifier_type | tests_format | count |", "|---|---|---|---|"]
            for k, n in d["verifier_types"].items():
                L.append("| " + " | ".join(k.split("|")) + f" | {n} |")
        if d["duplicate_prompt_verifier_conflicts"]:
            L += ["", "## Prompts seen twice with DIFFERENT verifier payloads (first kept)", ""]
            L += [f"- {s}: {n}" for s, n in d["duplicate_prompt_verifier_conflicts"].items()]
        if d["warnings"]:
            L += ["", "## Warnings", *[f"- {w}" for w in d["warnings"]]]
        return "\n".join(L) + "\n"
