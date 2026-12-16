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
from .extract import (PlaceholderResolver, apply_row_filters, extract_preference, extract_rl, extract_sft,
                      get_record_id, record_license)
from .filters import check_pair, check_prompt, check_response
from .hf_io import SourceMeta, iter_rows, license_flags, resolve_source_meta
from .normalize import clean_messages, prompt_for_output, render_prompt_text
from .report import Stats
from .utils import Reject, dedup_key, json_default, normalize_text, remove_path, short, stable_hash
from .validate import PENDING_STATUS, validate_record
from .writers import OutputWriter

STAGE_FOR_ROLE = {"sft": "dpo_pending", "preference": "dpo", "rl": "grpo"}


class Pipeline:
    def __init__(self, cfg: Dict[str, Any], resume: bool = False):
        self.cfg = cfg
        run = cfg["run"]
        self.out = Path(run["output_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.resume = resume
        self.naive = bool(run.get("naive"))
        self.stats = Stats()
        self._resume_plan: Dict[str, Optional[Dict[str, int]]] = {}
        if resume:
            self._load_resume_state()
        self.writer = OutputWriter(self.out, run["format"], run["compress"], run["shard_size"],
                                   run["parquet_row_group_rows"], resume=resume)
        self.dedup = Deduper(run["dedup_backend"], self.out / "_work" / "dedup.sqlite", fresh=not resume)
        self.token = os.environ.get(run["hf_token_env"])
        ex = cfg["extraction"]
        self.resolver = (PlaceholderResolver(self.token, max_memory_mb=ex["placeholder_max_memory_mb"],
                                             log=lambda m: print(f"[placeholder] {m}", flush=True))
                         if ex["resolve_hf_placeholders"] else None)
        self._rej_samples: Counter = Counter()
        self._quarantined: Counter = Counter()
        if resume:   # don't exceed the per-reason sample caps already written
            cap = run["rejection_samples_per_reason"]
            for (s, _st, r), n in self.stats.rejected.items():
                self._rej_samples[(s, r)] = min(n, cap)

    # ------------------------------------------------------------------ resume
    def _load_resume_state(self) -> None:
        """Restore stats from report.json and plan to re-read only what is listed in files_failed:
        {source: None (whole source) | {unit: rows already read}}."""
        rp = self.out / "report.json"
        if not rp.exists():
            raise FileNotFoundError(f"--resume needs a previous run in {self.out} (no report.json)")
        prev = json.loads(rp.read_text(encoding="utf-8"))
        self.stats = Stats.from_dict(prev)
        for f in self.stats.files_failed:
            src, unit = f["source"], f["file"]
            if unit in ("*", "file listing"):
                self._resume_plan[src] = None
            elif self._resume_plan.get(src, {}) is not None:
                self._resume_plan.setdefault(src, {})[unit] = int(f.get("rows_read") or 0)
        if self.cfg["run"]["dedup_backend"] == "memory":
            self.stats.warnings.append("resume with dedup_backend=memory: earlier keys are lost, duplicates possible")

    # ------------------------------------------------------------------ run
    def run(self, only: Optional[list] = None) -> Stats:
        t0 = time.time()
        self._manifest("resumed" if self.resume else "started")
        for src in self.cfg["sources"]:
            name = src["name"]
            if only and name not in only:
                continue
            if not src.get("enabled", True) and not only:
                continue                          # disabled in the config; run it explicitly with --only
            units: Optional[Dict[str, int]] = None
            if self.resume:
                if name not in self._resume_plan:
                    continue                      # finished earlier: outputs and dedup keys are kept
                units = self._resume_plan[name]
                retried = set(units) if units else None
                self.stats.files_failed = [f for f in self.stats.files_failed
                                           if not (f["source"] == name and (retried is None or f["file"] in retried))]
                self.stats.load_errors.pop(name, None)
                pinned = (self.stats.source_meta.get(name) or {}).get("revision")
                if pinned and not src.get("revision"):
                    src = {**src, "revision": pinned}   # resume reads the same commit
            try:
                self._process_source(src, units)
            except Exception as e:  # network/auth/etc: report it, continue with other sources
                err = f"{type(e).__name__}: {str(e)[:300]}"
                self.stats.load_errors[name].append(f"source-level: {err}")
                self.stats.files_failed.append({"source": name, "file": "*", "error": err, "rows_read": 0})
            self._checkpoint(f"source_done:{name}")
        self.dedup.close()
        self.writer.close()
        self._sync_external()
        self.stats.write(self.out)
        self._manifest("finished", elapsed_s=round(time.time() - t0, 1))
        return self.stats

    def _checkpoint(self, phase: str) -> None:
        """report.json + run_manifest.json after every source, so a crash keeps finished sources' numbers."""
        self.dedup.commit()
        self._sync_external()
        self.stats.write(self.out)
        self._manifest(phase)

    def _sync_external(self) -> None:
        if self.resolver is None:
            return
        self.stats.external_datasets = self.resolver.datasets
        for name, v in self.resolver.datasets.items():
            flags = v.get("license_flags") or []
            w = f"external placeholder dataset {name}: license `{v.get('license')}` flags {flags}"
            if flags and w not in self.stats.warnings:
                self.stats.warnings.append(w)

    def _manifest(self, phase: str, **extra: Any) -> None:
        versions = {}
        for pkg in ("datasets", "huggingface_hub", "pyarrow", "pyyaml"):
            try:
                versions[pkg] = metadata.version(pkg)
            except Exception:
                pass
        m = {"phase": phase, "time_utc": datetime.now(timezone.utc).isoformat(), "config_hash": config_hash(self.cfg),
             "versions": versions, "sources": self.stats.source_meta, "files_failed": self.stats.files_failed,
             "config": self.cfg, **extra}
        (self.out / "run_manifest.json").write_text(json.dumps(m, indent=2, default=json_default), encoding="utf-8")

    # ------------------------------------------------------------------ per source
    def _process_source(self, src: Dict[str, Any], units: Optional[Dict[str, int]] = None) -> None:
        name, run = src["name"], self.cfg["run"]
        meta = resolve_source_meta(src, self.token, log=lambda m: print(f"[{name}] {m}", flush=True))
        self.stats.source_meta[name] = meta.as_dict()
        flags = license_flags(meta.license)
        if flags:
            self.stats.warnings.append(f"{name}: license `{meta.license}` flags {flags}"
                                       + (f" - {src['license_notes']}" if src.get("license_notes") else ""))
        def on_err(where: str, e: Exception) -> None:
            err = f"{type(e).__name__}: {str(e)[:300]}"
            self.stats.load_errors[name].append(f"{where}: {err}")
            self.stats.files_failed.append({"source": name, "file": where, "error": err,
                                            "rows_read": self.stats.rows_read.get((name, where), (units or {}).get(where, 0))})

        for row, rc in iter_rows(src, run, meta, self.token, run["sample_per_source"], on_err, units=units):
            self.stats.read[name] += 1
            unit = rc.get("unit") or rc.get("file") or f"{rc.get('config')}/{rc.get('split')}"
            self.stats.rows_read[(name, unit)] = rc["index"] + 1
            if run["progress_every"] and self.stats.read[name] % run["progress_every"] == 0:
                print(f"[{name}] read {self.stats.read[name]:,}", flush=True)
            try:
                self._handle(src, meta, row, rc)
            except Reject as r:
                self._reject(src, meta, row, rc, r)
            except Exception as e:
                self._reject(src, meta, row, rc, Reject("unexpected_error", f"{type(e).__name__}: {e}"))

    def _handle(self, src, meta: SourceMeta, row, rc) -> None:
        apply_row_filters(row, src.get("row_filters"))
        for p in src.get("drop_fields") or []:
            row = remove_path(row, p)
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
        if src.get("subdomain_hint"):
            cls.subdomain = src["subdomain_hint"]
        return cls

    # ------------------------------------------------------------------ SFT -> dpo_pending
    def _sft(self, src, meta, rid, rc, row) -> None:
        cfg, run = self.cfg, self.cfg["run"]
        ex = extract_sft(row, src, src["extraction"])
        self.stats.extracted[src["name"]] += 1
        msgs = clean_messages(ex["prompt_msgs"])
        ptxt, resp = render_prompt_text(msgs), normalize_text(ex["response"])
        fence = src.get("response_code_fence")
        if fence and "```" not in resp:
            resp = f"```{fence}\n{resp}\n```"
        if self.naive:
            if not ptxt or not resp:
                raise Reject("empty_prompt" if not ptxt else "empty_response")
        else:
            check_prompt(ptxt, src["filters"])
            check_response(resp, ptxt, src["filters"])
        cls = self._classify(ptxt, resp, src, ex["meta"])
        if not run["emit_dpo_pending"]:
            raise Reject("dpo_pending_disabled")
        lic, prov = self._common(src, meta, rid, rc, row, cls, ex["meta"],
                                 {"reasoning_mode": src["extraction"]["reasoning"], "thinking": src.get("thinking"), **ex["ctx_info"], **ex["resp_info"]})
        rec = {"prompt": prompt_for_output(msgs, ptxt, src["extraction"]["prompt_format"]), "response": resp,
               "domain": cls.domain, "subdomain": cls.subdomain, "source": src["hf_id"], "license": lic,
               "status": PENDING_STATUS, "provenance": prov}
        probs = validate_record("dpo_pending", rec)
        if probs:
            raise Reject(f"validation:{probs[0]}", "; ".join(probs))
        if not self.naive:
            dup, _ = self.dedup.check_and_add("pending:exact", dedup_key(ptxt) + "\x1f" + dedup_key(resp))
            if dup:
                raise Reject("duplicate_prompt_response")
            cap = run["max_responses_per_prompt_pending"]
            if cap and self.dedup.bump("pending:prompt", dedup_key(ptxt)) > cap:
                raise Reject("max_responses_per_prompt_exceeded")
        self._finalize(src, "dpo_pending", rec, cls.domain)

    # ------------------------------------------------------------------ preference -> dpo
    def _preference(self, src, meta, rid, rc, row) -> None:
        pairs = extract_preference(row, src, src["extraction"])   # row-level Reject propagates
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
        check_prompt(ptxt, src["filters"])
        check_response(chosen, ptxt, src["filters"], "chosen")
        check_response(rejected, ptxt, src["filters"], "rejected")
        check_pair(chosen, rejected, src["filters"])
        cls = self._classify(ptxt, chosen, src, pair["meta"])
        lic, prov = self._common(src, meta, rid, rc, row, cls, pair["meta"],
                                 {"pair_strategy": pair["pair_meta"]["strategy"], "pair_meta": pair["pair_meta"], "pair_index": i})
        rec = {"prompt": prompt_for_output(msgs, ptxt, src["extraction"]["prompt_format"]), "chosen": chosen,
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
        ex = extract_rl(row, src, src["extraction"], id_path, self.resolver)
        self.stats.extracted[src["name"]] += 1
        if ex.get("structured_prompt"):        # tool-call trajectories: items kept verbatim
            ptxt, prompt_out = normalize_text(ex["prompt_text"]), ex["prompt_items"]
        else:
            msgs = clean_messages(ex["prompt_msgs"])
            ptxt = render_prompt_text(msgs)
            prompt_out = prompt_for_output(msgs, ptxt, src["extraction"]["prompt_format"])
        if self.naive:
            if not ptxt:
                raise Reject("empty_prompt")
        else:
            check_prompt(ptxt, src["filters"])
        cls = self._classify(ptxt, "", src, ex["meta"])
        extra = {"prompt_source": ex["prompt_source"]}
        if ex["answer_source"]:
            extra["answer_source"] = ex["answer_source"]
        if ex["placeholder"] is not None:
            extra.update({"external_prompt": ex["placeholder"], "needs_manual_check": True})
            if ex["placeholder_resolution"]:
                extra["placeholder_resolution"] = ex["placeholder_resolution"]
        if ex["raw_question"]:
            extra["raw_question"] = ex["raw_question"]
        lic, prov = self._common(src, meta, rid, rc, row, cls, ex["meta"], extra)
        rec = {"prompt": prompt_out, "domain": cls.domain,
               "subdomain": cls.subdomain, "verifier_type": ex["verifier_type"],
               "verifier_metadata": ex["verifier_metadata"], "source": src["hf_id"], "license": lic, "provenance": prov}
        probs = validate_record("grpo", rec)
        if probs:
            raise Reject(f"validation:{probs[0]}", "; ".join(probs))
        vhash = stable_hash(json.dumps(ex["verifier_metadata"], sort_keys=True, default=json_default))
        dup, differs = (False, False) if self.naive else self.dedup.check_and_add("grpo:prompt", dedup_key(ptxt), vhash)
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
