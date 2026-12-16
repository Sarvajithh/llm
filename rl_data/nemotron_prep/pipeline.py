"""Orchestrator: read -> extract -> normalize -> filter -> classify -> validate -> dedup -> write.

Stages by source role
  sft         -> dpo_pending/   (responses WITHOUT preference labels; never presented as DPO pairs)
  preference  -> dpo/           (only reliably identified chosen/rejected pairs)
  rl          -> grpo/          (prompt + verifier payload; reward computation stays outside)
Every drop is a Reject(reason) that is counted per (source, stage, reason); a bounded sample of each
reason is written to rejections/, and records with possibly-recoverable verifier info go to quarantine/.
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, Optional

from .classify import classify
from .config import config_hash
from .dedup import Deduper
from .extract import (PlaceholderResolver, extract_preference, extract_rl, extract_sft,
                      get_record_id, record_license)
from .filters import check_pair, check_prompt, check_response
from .hf_io import SourceMeta, iter_rows, license_flags, resolve_source_meta
from .normalize import clean_messages, prompt_for_output, render_prompt_text
from .report import Stats
from .utils import Reject, dedup_key, json_default, normalize_text, short, stable_hash
from .validate import PENDING_STATUS, validate_record
from .writers import OutputWriter

STAGE_FOR_ROLE = {"sft": "dpo_pending", "preference": "dpo", "rl": "grpo"}


class Pipeline:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        run = cfg["run"]
        self.out = Path(run["output_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.stats = Stats()
        self.writer = OutputWriter(self.out, run["format"], run["compress"], run["shard_size"])
        self.dedup = Deduper(run["dedup_backend"], self.out / "_work" / "dedup.sqlite")
        self.token = os.environ.get(run["hf_token_env"])
        self.resolver = PlaceholderResolver(self.token) if cfg["extraction"]["resolve_hf_placeholders"] else None
        self._rej_samples: Counter = Counter()
        self._quarantined: Counter = Counter()

    # ------------------------------------------------------------------ run
    def run(self, only: Optional[list] = None) -> Stats:
        t0 = time.time()
        self._manifest("started")
        for src in self.cfg["sources"]:
            if only and src["name"] not in only:
                continue
            try:
                self._process_source(src)
            except Exception as e:  # network/auth/etc: report it, continue with other sources
                self.stats.load_errors[src["name"]].append(f"source-level: {type(e).__name__}: {e}")
        self.dedup.close()
        self.writer.close()
        self.stats.write(self.out)
        self._manifest("finished", elapsed_s=round(time.time() - t0, 1))
        return self.stats

    def _manifest(self, phase: str, **extra: Any) -> None:
        versions = {}
        for pkg in ("datasets", "huggingface_hub", "pyarrow", "pyyaml"):
            try:
                versions[pkg] = metadata.version(pkg)
            except Exception:
                pass
        m = {"phase": phase, "time_utc": datetime.now(timezone.utc).isoformat(), "config_hash": config_hash(self.cfg),
             "versions": versions, "sources": self.stats.source_meta, "config": self.cfg, **extra}
        (self.out / "run_manifest.json").write_text(json.dumps(m, indent=2, default=json_default), encoding="utf-8")

    # ------------------------------------------------------------------ per source
    def _process_source(self, src: Dict[str, Any]) -> None:
        name, run = src["name"], self.cfg["run"]
        meta = resolve_source_meta(src, self.token)
        self.stats.source_meta[name] = meta.as_dict()
        flags = license_flags(meta.license)
        if flags:
            self.stats.warnings.append(f"{name}: license `{meta.license}` flags {flags}"
                                       + (f" - {src['license_notes']}" if src.get("license_notes") else ""))
        on_err = lambda where, e: self.stats.load_errors[name].append(f"{where}: {type(e).__name__}: {str(e)[:300]}")
        for row, rc in iter_rows(src, run, meta, self.token, run["sample_per_source"], on_err):
            self.stats.read[name] += 1
            if run["progress_every"] and self.stats.read[name] % run["progress_every"] == 0:
                print(f"[{name}] read {self.stats.read[name]:,}", flush=True)
            try:
                self._handle(src, meta, row, rc)
            except Reject as r:
                self._reject(src, meta, row, rc, r)
            except Exception as e:
                self._reject(src, meta, row, rc, Reject("unexpected_error", f"{type(e).__name__}: {e}"))

    def _handle(self, src, meta: SourceMeta, row, rc) -> None:
        rid, id_path = get_record_id(row, src, rc)
        role = src["role"]
        if role == "sft":
            self._sft(src, meta, rid, rc, row)
        elif role == "preference":
            self._preference(src, meta, rid, rc, row)
        else:
            self._rl(src, meta, rid, id_path, rc, row)

    # ------------------------------------------------------------------ shared builders
    def _common(self, src, meta: SourceMeta, rid, rc, row, cls, meta_fields, extra: Dict[str, Any]):
        lic = record_license(row, src)
        lic_src = "record" if lic else meta.license_source
        lic = lic or meta.license
        flags = license_flags(lic)
        blocked = [f for f in flags if f in self.cfg["run"]["block_license_flags"]]
        if blocked:
            raise Reject(f"license_blocked:{blocked[0]}", lic)
        prov = {"source_dataset": src["hf_id"], "source_name": src["name"], "source_role": src["role"],
                "revision": meta.revision, "config": rc["config"], "split": rc["split"], "file": rc["file"],
                "row_index": rc["index"], "original_id": rid.value, "id_synthetic": rid.synthetic,
                "license_source": lic_src, "license_name": meta.license_name, "license_link": meta.license_link,
                "license_flags": flags, "license_notes": src.get("license_notes"),
                "classification": {"method": cls.method, "scores": cls.scores},
                "source_meta": meta_fields, **cls.extra, **extra}
        return lic, prov

    def _finalize(self, src, stage: str, rec: Dict[str, Any], group: str) -> None:
        probs = validate_record(stage, rec)
        if probs:
            raise Reject(f"validation:{probs[0]}", "; ".join(probs))
        self.writer.write(stage, group, rec)
        self.stats.accepted[(src["name"], stage)] += 1
        self.stats.domains[(stage, rec["domain"], rec["subdomain"])] += 1
        self.stats.licenses[(stage, src["name"], rec["license"])] += 1
        for fl in rec["provenance"]["license_flags"]:
            self.stats.license_flags[(stage, src["name"], fl)] += 1

    def _classify(self, prompt_text, response, src, meta_fields):
        cls = classify(prompt_text, response, src, meta_fields)
        if cls.domain is None:
            raise Reject("domain_out_of_scope_or_unclassified", f"scores={cls.scores}")
        return cls

    # ------------------------------------------------------------------ SFT -> dpo_pending
    def _sft(self, src, meta, rid, rc, row) -> None:
        cfg, run = self.cfg, self.cfg["run"]
        ex = extract_sft(row, src, cfg["extraction"])
        self.stats.extracted[src["name"]] += 1
        msgs = clean_messages(ex["prompt_msgs"])
        ptxt, resp = render_prompt_text(msgs), normalize_text(ex["response"])
        check_prompt(ptxt, cfg["filters"])
        check_response(resp, ptxt, cfg["filters"])
        cls = self._classify(ptxt, resp, src, ex["meta"])
        if not run["emit_dpo_pending"]:
            raise Reject("dpo_pending_disabled")
        lic, prov = self._common(src, meta, rid, rc, row, cls, ex["meta"],
                                 {"reasoning_mode": cfg["extraction"]["reasoning"], **ex["ctx_info"], **ex["resp_info"]})
        rec = {"prompt": prompt_for_output(msgs, ptxt, cfg["extraction"]["prompt_format"]), "response": resp,
               "domain": cls.domain, "subdomain": cls.subdomain, "source": src["hf_id"], "license": lic,
               "status": PENDING_STATUS, "provenance": prov}
        probs = validate_record("dpo_pending", rec)
        if probs:
            raise Reject(f"validation:{probs[0]}", "; ".join(probs))
        dup, _ = self.dedup.check_and_add("pending:exact", dedup_key(ptxt) + "\x1f" + dedup_key(resp))
        if dup:
            raise Reject("duplicate_prompt_response")
        cap = run["max_responses_per_prompt_pending"]
        if cap and self.dedup.bump("pending:prompt", dedup_key(ptxt)) > cap:
            raise Reject("max_responses_per_prompt_exceeded")
        self._finalize(src, "dpo_pending", rec, cls.domain)

    # ------------------------------------------------------------------ preference -> dpo
    def _preference(self, src, meta, rid, rc, row) -> None:
        pairs = extract_preference(row, src, self.cfg["extraction"])   # row-level Reject propagates
        self.stats.extracted[src["name"]] += len(pairs)
        for i, pair in enumerate(pairs):
            try:
                self._pair(src, meta, rid, rc, row, pair, i)
            except Reject as r:
                self._reject(src, meta, row, rc, r)

    def _pair(self, src, meta, rid, rc, row, pair, i) -> None:
        cfg, run = self.cfg, self.cfg["run"]
        msgs = clean_messages(pair["prompt_msgs"])
        ptxt = render_prompt_text(msgs)
        chosen, rejected = normalize_text(pair["chosen"]), normalize_text(pair["rejected"])
        check_prompt(ptxt, cfg["filters"])
        check_response(chosen, ptxt, cfg["filters"], "chosen")
        check_response(rejected, ptxt, cfg["filters"], "rejected")
        check_pair(chosen, rejected, cfg["filters"])
        cls = self._classify(ptxt, chosen, src, pair["meta"])
        lic, prov = self._common(src, meta, rid, rc, row, cls, pair["meta"],
                                 {"pair_strategy": pair["pair_meta"]["strategy"], "pair_meta": pair["pair_meta"], "pair_index": i})
        rec = {"prompt": prompt_for_output(msgs, ptxt, cfg["extraction"]["prompt_format"]), "chosen": chosen,
               "rejected": rejected, "domain": cls.domain, "subdomain": cls.subdomain,
               "source": src["hf_id"], "license": lic, "provenance": prov}
        probs = validate_record("dpo", rec)
        if probs:
            raise Reject(f"validation:{probs[0]}", "; ".join(probs))
        dup, _ = self.dedup.check_and_add("dpo:exact", "\x1f".join(map(dedup_key, (ptxt, chosen, rejected))))
        if dup:
            raise Reject("duplicate_pair")
        cap = run["max_pairs_per_prompt"]
        if cap and self.dedup.bump("dpo:prompt", dedup_key(ptxt)) > cap:
            raise Reject("max_pairs_per_prompt_exceeded")
        self._finalize(src, "dpo", rec, cls.domain)

    # ------------------------------------------------------------------ rl -> grpo
    def _rl(self, src, meta, rid, id_path, rc, row) -> None:
        cfg = self.cfg
        ex = extract_rl(row, src, cfg["extraction"], id_path, self.resolver)
        self.stats.extracted[src["name"]] += 1
        msgs = clean_messages(ex["prompt_msgs"])
        ptxt = render_prompt_text(msgs)
        check_prompt(ptxt, cfg["filters"])
        cls = self._classify(ptxt, "", src, ex["meta"])
        extra = {"prompt_source": ex["prompt_source"]}
        if ex["placeholder"] is not None:
            extra.update({"external_prompt": ex["placeholder"], "needs_manual_check": True})
        if ex["raw_question"]:
            extra["raw_question"] = ex["raw_question"]
        lic, prov = self._common(src, meta, rid, rc, row, cls, ex["meta"], extra)
        rec = {"prompt": prompt_for_output(msgs, ptxt, cfg["extraction"]["prompt_format"]), "domain": cls.domain,
               "subdomain": cls.subdomain, "verifier_type": ex["verifier_type"],
               "verifier_metadata": ex["verifier_metadata"], "source": src["hf_id"], "license": lic, "provenance": prov}
        probs = validate_record("grpo", rec)
        if probs:
            raise Reject(f"validation:{probs[0]}", "; ".join(probs))
        vhash = stable_hash(json.dumps(ex["verifier_metadata"], sort_keys=True, default=json_default))
        dup, differs = self.dedup.check_and_add("grpo:prompt", dedup_key(ptxt), vhash)
        if dup:
            if differs:
                self.stats.dup_conflicts[src["name"]] += 1
                raise Reject("duplicate_prompt_conflicting_verifier")
            raise Reject("duplicate_prompt")
        fmt = ex["verifier_metadata"].get("tests_format")
        self.stats.verifier_types[(cls.domain, ex["verifier_type"], fmt or "-")] += 1
        if fmt and fmt.startswith(("unrecognized", "opaque")):
            self.stats.warnings.append(f"{src['name']}: tests kept in unrecognised format `{fmt}` (reward code must interpret raw tests)")
        self._finalize(src, "grpo", rec, cls.domain)

    # ------------------------------------------------------------------ rejection accounting
    def _reject(self, src, meta, row, rc, r: Reject) -> None:
        stage = STAGE_FOR_ROLE[src["role"]]
        name, run = src["name"], self.cfg["run"]
        self.stats.rejected[(name, stage, r.reason)] += 1
        key = (name, r.reason)
        if self._rej_samples[key] < run["rejection_samples_per_reason"]:
            self._rej_samples[key] += 1
            self.writer.append_jsonl(f"rejections/{name}.jsonl", {
                "reason": r.reason, "detail": r.detail, "stage": stage, "revision": meta.revision,
                "file": rc["file"], "split": rc["split"], "row_index": rc["index"],
                "preview": short(json.dumps(row, ensure_ascii=False, default=json_default), 400)})
        if r.reason in src["quarantine_reasons"] and self._quarantined[key] < run["quarantine_max_per_reason"]:
            self._quarantined[key] += 1
            self.writer.append_jsonl(f"quarantine/{name}/{r.reason}.jsonl", {
                "reason": r.reason, "detail": r.detail, "revision": meta.revision, "file": rc["file"],
                "split": rc["split"], "row_index": rc["index"], "raw": row})
