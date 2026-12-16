"""`build`: cleaned stage records (output of `run`) -> per-expert train / validation / test sets.

Per pool (e.g. math/sft, code/sft_general, code/rl):
  1. token lengths with the target tokenizer + chat template; items over the pool limit are dropped
     (naive build: the response is truncated instead)
  2. one item per problem: the shortest by tokens (naive build: every item kept)
  3. held-out split by problem hash, identical in every pool and source -> test / validation / train
  4. decontamination of train: 13-gram overlap with the evaluation benchmarks AND with every held-out
     problem of every pool (catches the same problem phrased by another source)
  5. stratified, seeded, nested sampling: strata interleaved by smooth weighted round-robin, items in seeded
     hash order inside each stratum; the budget takes a prefix, so a smaller budget is a subset of a larger one
     (each train record carries build.sample_rank)
  6. RL pools also get generation exports {id, prompt, verifier} for RFT/DPO/GRPO sampling and evaluation.
Everything is deterministic given (inputs, config, seed, tokenizer) and recorded in build_manifest.json.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Set, Tuple

import yaml

from .config import deep_merge
from .tokens import make_counter, prompt_messages
from .utils import get_path, json_default, stable_hash
from .validate import _read_file

BUILD_DEFAULTS: Dict[str, Any] = {
    "input_dir": "out",
    "naive_input_dir": "out_naive",
    "output_dir": "data/experts",
    "naive_output_dir": "data/experts_naive",
    "seed": 1234,
    "tokenizer": "Qwen/Qwen3-1.7B",          # same vocabulary/template as Qwen3-1.7B-Base
    "tokenizer_revision": None,
    "split": {"buckets": 1000, "test": 30, "validation": 20},   # 3% test, 2% validation
    "max_eval_items": 1000,                  # per pool and held-out split (seeded subset)
    "max_stratum_share": 0.35,
    "chars_per_token_ceiling": 8,            # > max_tokens * 8 chars is over the limit without tokenizing
    "survival_thresholds": [1024, 2048, 4096, 8192],
    "decontamination": {"ngram": 13, "against_heldout": True, "benchmarks": []},
}
POOL_DEFAULTS: Dict[str, Any] = {
    "stage": None,             # dpo_pending (SFT responses) | grpo (RL prompts with verifiers)
    "sources": [],
    "thinking": True,          # chat template enable_thinking when counting / rendering prompts
    "max_tokens": None,        # SFT: prompt + response
    "max_prompt_tokens": None,  # RL: prompt only
    "per_problem": 1,          # SFT: keep the N shortest responses per problem
    "budget": {"tokens": None, "items": None},
    "strata": ["subdomain"],   # dotted paths into the record (e.g. provenance.source_name)
}

SPLITS = ("train", "validation", "test")
_BOILERPLATE = [
    r"you are a helpful and harmless assistant\.?[^\n]*",
    r"you should think step-by-step before responding to the instruction below\.?",
    r"(please )?(put|enclose|write) your (final )?answer (with)?in(side)? \\boxed\{\}\.?",
    r"please reason step by step,? and put your final answer within \\boxed\{\}\.?",
    r"(please )?solve this (math )?problem\.?",
    r"solve the following (math|coding) problem[^:\n]*[:.]?",
    r"solve the following coding problem using the programming language \w+:?",
]
_BOILER_RE = re.compile("|".join(f"(?:{p})" for p in _BOILERPLATE), re.I)
_NONWORD = re.compile(r"[^0-9a-z]+")


# ----------------------------------------------------------------------------- text helpers
def prompt_text(prompt: Any) -> str:
    """The problem as text: a string prompt, or the user (and system) contents of a message list."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        return "\n".join(m.get("content") or "" for m in prompt
                         if isinstance(m, dict) and m.get("role") in ("user", "system") and isinstance(m.get("content"), str))
    return str(prompt or "")


def problem_key(text: str) -> str:
    """Normalized problem text: instruction boilerplate removed, lowercase, alphanumerics only."""
    t = _BOILER_RE.sub(" ", text.lower())
    return " ".join(_NONWORD.sub(" ", t).split())


def split_of(key: str, sp: Dict[str, int]) -> str:
    b = int(stable_hash("split", key)[:12], 16) % sp["buckets"]
    if b < sp["test"]:
        return "test"
    if b < sp["test"] + sp["validation"]:
        return "validation"
    return "train"


def ngram_hashes(text_or_key: str, n: int, already_key: bool = False) -> Set[int]:
    words = (text_or_key if already_key else problem_key(text_or_key)).split()
    if not words:
        return set()
    grams = [" ".join(words)] if len(words) < n else [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    return {int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") for g in grams}


# ----------------------------------------------------------------------------- config
def load_build_config(path: str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return finalize_build_config(raw, overrides)


def finalize_build_config(raw: Dict[str, Any], overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    b = deep_merge(BUILD_DEFAULTS, raw.get("build"))
    b = deep_merge(b, overrides or {})
    experts: Dict[str, Dict[str, Any]] = {}
    for ename, e in (raw.get("experts") or {}).items():
        pools = {}
        for pname, p in (e.get("pools") or {}).items():
            pool = deep_merge(POOL_DEFAULTS, p)
            if pool["stage"] not in ("dpo_pending", "grpo"):
                raise ValueError(f"{ename}/{pname}: stage must be dpo_pending or grpo")
            if not pool["sources"]:
                raise ValueError(f"{ename}/{pname}: no sources")
            pool["kind"] = "sft" if pool["stage"] == "dpo_pending" else "rl"
            if pool["kind"] == "sft" and not pool["max_tokens"]:
                raise ValueError(f"{ename}/{pname}: SFT pools need max_tokens")
            pools[pname] = pool
        experts[ename] = {"pools": pools}
    if not experts:
        raise ValueError("experts: nothing configured")
    return {"build": b, "experts": experts}


# ----------------------------------------------------------------------------- benchmarks
BenchmarkLoader = Callable[[Dict[str, Any]], List[str]]


def hub_benchmark_texts(bm: Dict[str, Any]) -> List[str]:
    """Download the benchmark's files (retried) and return the configured text fields per item."""
    from huggingface_hub import hf_hub_download

    from .hf_io import _read_local
    from .netretry import with_retry

    texts = []
    for f in bm["files"]:
        path = with_retry(lambda f=f: hf_hub_download(bm["hf_id"], f, repo_type="dataset", revision=bm.get("revision")),
                          f"benchmark {bm['name']} {f}", log=lambda m: print(f"[build] {m}", flush=True))
        for row in _read_local(path):
            parts = [get_path(row, k) for k in bm["fields"]]
            texts.append("\n".join(p if isinstance(p, str) else json.dumps(p) for p in parts if p))
    return texts


def benchmark_index(benchmarks: List[Dict[str, Any]], n: int, cache_dir: Path, loader: BenchmarkLoader,
                    allow_missing: bool) -> Tuple[Dict[str, Set[int]], List[str]]:
    idx, missing = {}, []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for bm in benchmarks:
        if not bm.get("enabled", True):
            continue
        key = stable_hash(json.dumps(bm, sort_keys=True), str(n))[:12]
        cp = cache_dir / f"{bm['name']}.{key}.json"
        if cp.exists():
            idx[bm["name"]] = set(json.loads(cp.read_text(encoding="utf-8")))
            continue
        try:
            grams: Set[int] = set()
            for t in loader(bm):
                grams |= ngram_hashes(t, n)
        except Exception as e:
            if not allow_missing:
                raise RuntimeError(f"benchmark {bm['name']} could not be loaded for decontamination: "
                                   f"{type(e).__name__}: {e}") from e
            missing.append(f"{bm['name']}: {type(e).__name__}: {str(e)[:160]}")
            continue
        cp.write_text(json.dumps(sorted(grams)), encoding="utf-8")
        idx[bm["name"]] = grams
    return idx, missing


# ----------------------------------------------------------------------------- reading
def iter_stage(root: str, stage: str, sources: Iterable[str]) -> Iterator[Tuple[Tuple[str, int], Dict[str, Any]]]:
    want = set(sources)
    for path in sorted(glob.glob(os.path.join(root, stage, "*", "part-*"))):
        for i, rec in enumerate(_read_file(path)):
            if (rec.get("provenance") or {}).get("source_name") in want:
                yield (path, i), rec


def record_id(rec: Dict[str, Any], loc: Tuple[str, int]) -> str:
    p = rec.get("provenance") or {}
    return f"{p.get('source_name')}:{p.get('original_id') or loc}"


# ----------------------------------------------------------------------------- sampling
def capped_shares(counts: Dict[Any, int], cap: float) -> Dict[Any, float]:
    total = sum(counts.values())
    if not total:
        return {}
    shares = {k: v / total for k, v in counts.items()}
    if len(shares) * cap < 1:          # cap infeasible (too few strata): keep natural shares
        return shares
    fixed: Dict[Any, float] = {}
    while True:
        free = {k: s for k, s in shares.items() if k not in fixed}
        over = [k for k, s in free.items() if s > cap]
        if not over:
            break
        for k in over:
            fixed[k] = cap
        rest = 1 - sum(fixed.values())
        ftot = sum(counts[k] for k in shares if k not in fixed)
        for k in shares:
            if k not in fixed:
                shares[k] = rest * counts[k] / ftot if ftot else 0
        shares.update(fixed)
    return shares


def interleave(strata: Dict[Any, List[Any]], shares: Dict[Any, float]) -> Iterator[Any]:
    """Smooth weighted round-robin over strata (each list already in seeded order)."""
    pos = {k: 0 for k in strata}
    live = {k for k in strata if strata[k]}
    cur = {k: 0.0 for k in strata}
    while live:
        tot = sum(shares[k] for k in live) or 1.0
        for k in live:
            cur[k] += shares[k] / tot
        pick = max(sorted(live, key=str), key=lambda k: cur[k])
        cur[pick] -= 1.0
        yield strata[pick][pos[pick]]
        pos[pick] += 1
        if pos[pick] >= len(strata[pick]):
            live.discard(pick)


# ----------------------------------------------------------------------------- the build
class Builder:
    def __init__(self, cfg: Dict[str, Any], naive: bool = False, counter=None,
                 benchmark_loader: BenchmarkLoader = hub_benchmark_texts, allow_missing_benchmarks: bool = False,
                 only_experts: Optional[List[str]] = None, log=print):
        self.cfg, self.b, self.naive = cfg, cfg["build"], naive
        self.counter = counter or make_counter(self.b["tokenizer"], self.b["tokenizer_revision"])
        self.bm_loader, self.allow_missing = benchmark_loader, allow_missing_benchmarks
        self.experts = {k: v for k, v in cfg["experts"].items() if not only_experts or k in only_experts}
        self.inp = Path(self.b["naive_input_dir"] if naive else self.b["input_dir"])
        self.out = Path(self.b["naive_output_dir"] if naive else self.b["output_dir"])
        self.log = log
        self.report: Dict[str, Any] = {"naive": naive, "pools": {}, "warnings": []}

    # -- pass 1: lengths, problem keys, splits, per-problem selection
    def _pass1(self, ename: str, pname: str, pool: Dict[str, Any], heldout: Set[int]) -> List[Dict[str, Any]]:
        st = Counter()
        lengths: List[int] = []
        entries: List[Dict[str, Any]] = []
        n = self.b["decontamination"]["ngram"]
        ceiling = self.b["chars_per_token_ceiling"]
        for loc, rec in iter_stage(str(self.inp), pool["stage"], pool["sources"]):
            st["read"] += 1
            ptxt = prompt_text(rec.get("prompt"))
            key = problem_key(ptxt)
            if not key:
                st["empty_problem"] += 1
                continue
            split = split_of(key, self.b["split"])
            ptoks = self.counter.count_prompt(rec["prompt"] if isinstance(rec["prompt"], (str, list)) else ptxt,
                                              pool["thinking"])
            truncated = False
            if pool["kind"] == "sft":
                limit = pool["max_tokens"]
                resp = rec.get("response") or ""
                if len(ptxt) + len(resp) > limit * ceiling:
                    total = None                       # certainly over the limit: not tokenized
                else:
                    total = ptoks + self.counter.count_text(resp)
                lengths.append(total if total is not None else 10 ** 9)
                if total is None or total > limit:
                    if self.naive and ptoks < limit - 16:
                        truncated, total = True, limit   # naive: cut the response instead of dropping
                    else:
                        st["too_many_tokens"] += 1
                        continue
                tokens = total
            else:
                lengths.append(ptoks)
                if pool["max_prompt_tokens"] and ptoks > pool["max_prompt_tokens"]:
                    st["prompt_too_many_tokens"] += 1
                    continue
                tokens = ptoks
            rid = record_id(rec, loc)
            e = {"loc": loc, "id": rid, "key": key, "split": split, "tokens": tokens, "prompt_tokens": ptoks,
                 "truncated": truncated, "rank": stable_hash(str(self.b["seed"]), rid),
                 "stratum": tuple(str(get_path(rec, s) if "." in s else rec.get(s, get_path(rec, "provenance." + s)))
                                  for s in pool["strata"])}
            if split != "train" and self.b["decontamination"]["against_heldout"]:
                heldout |= ngram_hashes(key, n, already_key=True)
            entries.append(e)
        # one item per problem (shortest; ties by seeded rank). Naive: keep everything.
        if pool["kind"] == "sft" and not self.naive:
            by_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for e in entries:
                by_key[e["key"]].append(e)
            kept = []
            for k, grp in by_key.items():
                grp.sort(key=lambda e: (e["tokens"], e["rank"]))
                kept += grp[: pool["per_problem"]]
                st["not_shortest_for_problem"] += max(0, len(grp) - pool["per_problem"])
            entries = kept
        elif pool["kind"] == "rl":
            seen: Dict[str, Dict[str, Any]] = {}
            for e in sorted(entries, key=lambda e: e["rank"]):
                if e["key"] in seen:
                    st["duplicate_problem"] += 1
                else:
                    seen[e["key"]] = e
            entries = list(seen.values())
        thr = self.b["survival_thresholds"]
        st_len = {f"<= {t}": round(sum(1 for x in lengths if x <= t) / len(lengths), 4) if lengths else None for t in thr}
        self.report["pools"][f"{ename}/{pname}"] = {"counts": st, "token_survival": st_len,
                                                    "items_measured": len(lengths)}
        return entries

    # -- pass 2: decontaminate train against benchmarks + held-out
    def _decontaminate(self, ename, pname, pool, entries, bench: Dict[str, Set[int]], heldout: Set[int]) -> List[Dict[str, Any]]:
        n = self.b["decontamination"]["ngram"]
        train = {e["loc"]: e for e in entries if e["split"] == "train"}
        hits = Counter()
        bad: Set[Tuple[str, int]] = set()
        for loc, rec in iter_stage(str(self.inp), pool["stage"], pool["sources"]):
            if loc not in train:
                continue
            g = ngram_hashes(train[loc]["key"], n, already_key=True)
            for name, idx in bench.items():
                if g & idx:
                    hits[f"benchmark:{name}"] += 1
                    bad.add(loc)
            if loc not in bad and g & heldout:
                hits["heldout_problem"] += 1
                bad.add(loc)
        self.report["pools"][f"{ename}/{pname}"]["contaminated"] = dict(hits)
        return [e for e in entries if e["loc"] not in bad]

    # -- sampling
    def _sample(self, pool, entries) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
        out: Dict[str, List[Dict[str, Any]]] = {}
        for sp in ("validation", "test"):
            items = sorted((e for e in entries if e["split"] == sp), key=lambda e: e["rank"])
            out[sp] = items[: self.b["max_eval_items"]]
        train = [e for e in entries if e["split"] == "train"]
        if self.naive:
            strata = {("all",): sorted(train, key=lambda e: e["rank"])}
        else:
            strata: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
            for e in train:
                strata[e["stratum"]].append(e)
            for k in strata:
                strata[k].sort(key=lambda e: e["rank"])
        shares = capped_shares({k: len(v) for k, v in strata.items()}, self.b["max_stratum_share"])
        bt, bi = pool["budget"].get("tokens"), pool["budget"].get("items")
        picked, tok = [], 0
        for e in interleave(strata, shares):
            if (bi and len(picked) >= bi) or (bt and tok + e["tokens"] > bt):
                break
            e["sample_rank"] = len(picked)
            picked.append(e)
            tok += e["tokens"]
        out["train"] = picked
        return picked, out

    # -- pass 3: write
    def _write(self, ename, pname, pool, chosen: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        d = self.out / ename / pname
        d.mkdir(parents=True, exist_ok=True)
        where = {e["loc"]: (sp, e) for sp, es in chosen.items() for e in es}
        fhs = {sp: open(d / f"{sp}.jsonl", "w", encoding="utf-8") for sp in SPLITS}
        gen = {sp: open(d / f"generation_{sp}.jsonl", "w", encoding="utf-8") for sp in SPLITS} if pool["kind"] == "rl" else {}
        try:
            for loc, rec in iter_stage(str(self.inp), pool["stage"], pool["sources"]):
                if loc not in where:
                    continue
                sp, e = where[loc]
                if e["truncated"]:
                    keep = max(0, pool["max_tokens"] - e["prompt_tokens"] - 1)
                    rec["response"] = self.counter.truncate(rec.get("response") or "", keep)
                rec["build"] = {"expert": ename, "pool": pname, "split": sp, "tokens": e["tokens"],
                                "problem_hash": stable_hash(e["key"])[:16], "stratum": list(e["stratum"]),
                                "sample_rank": e.get("sample_rank"), "truncated": e["truncated"],
                                "thinking": pool["thinking"], "naive": self.naive}
                fhs[sp].write(json.dumps(rec, ensure_ascii=False, default=json_default) + "\n")
                if gen:
                    gen[sp].write(json.dumps(generation_item(rec, e["id"], ename, pool, self.counter),
                                             ensure_ascii=False, default=json_default) + "\n")
        finally:
            for fh in list(fhs.values()) + list(gen.values()):
                fh.close()
        tr = chosen["train"]
        strata = Counter(" / ".join(e["stratum"]) for e in tr)
        return {"train_items": len(tr), "train_tokens": sum(e["tokens"] for e in tr),
                "validation_items": len(chosen["validation"]), "test_items": len(chosen["test"]),
                "train_strata": dict(strata.most_common())}

    def run(self) -> Dict[str, Any]:
        rep_path = self.inp / "report.json"
        if rep_path.exists():
            inrep = json.loads(rep_path.read_text(encoding="utf-8"))
            if inrep.get("files_failed"):
                self.report["warnings"].append(f"input {self.inp} has files_failed: the data is incomplete")
        else:
            self.report["warnings"].append(f"no report.json in {self.inp}")
        dc = self.b["decontamination"]
        bench, missing = benchmark_index(dc.get("benchmarks") or [], dc["ngram"], self.out / "_work" / "benchmarks",
                                         self.bm_loader, self.allow_missing)
        self.report["benchmarks"] = {k: len(v) for k, v in bench.items()}
        self.report["warnings"] += [f"benchmark not used for decontamination: {m}" for m in missing]
        pools = [(en, pn, p) for en, e in self.experts.items() for pn, p in e["pools"].items()
                 if not self.naive or p["kind"] == "sft"]
        heldout: Set[int] = set()
        entries = {}
        for en, pn, p in pools:
            self.log(f"[build] {en}/{pn}: measuring")
            entries[(en, pn)] = self._pass1(en, pn, p, heldout)
        for en, pn, p in pools:
            self.log(f"[build] {en}/{pn}: decontaminating, sampling, writing")
            clean = self._decontaminate(en, pn, p, entries[(en, pn)], bench, heldout)
            _, chosen = self._sample(p, clean)
            self.report["pools"][f"{en}/{pn}"].update(self._write(en, pn, p, chosen))
        self._write_reports()
        return self.report

    def _write_reports(self) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        man = {"time_utc": datetime.now(timezone.utc).isoformat(), "naive": self.naive, "input_dir": str(self.inp),
               "tokenizer": getattr(self.counter, "name", None), "config": self.cfg,
               "config_hash": stable_hash(json.dumps(self.cfg, sort_keys=True, default=str))[:16]}
        rp = self.inp / "report.json"
        if rp.exists():
            man["input_report_hash"] = stable_hash(rp.read_text(encoding="utf-8"))[:16]
        (self.out / "build_manifest.json").write_text(json.dumps(man, indent=2, default=json_default), encoding="utf-8")
        (self.out / "build_report.json").write_text(json.dumps(self.report, indent=2, default=json_default), encoding="utf-8")
        (self.out / "build_report.md").write_text(render_build_report(self.report), encoding="utf-8")


def generation_item(rec: Dict[str, Any], rid: str, expert: str, pool: Dict[str, Any], counter) -> Dict[str, Any]:
    """{id, prompt, verifier} line for RFT/DPO/GRPO sampling and held-out evaluation."""
    vm = rec.get("verifier_metadata") or {}
    vt = rec.get("verifier_type")
    if vt == "math_answer":
        ver = {k: vm.get(k) for k in ("expected_answer", "expected_answer_clean", "expected_answer_kind")}
    elif vt == "unit_tests":
        ver = {"tests": vm.get("tests"), "tests_format": vm.get("tests_format"), "num_tests": vm.get("num_tests"),
               "named": vm.get("named")}
    else:
        ver = {k: v for k, v in vm.items() if k != "extra_fields"}
    msgs = prompt_messages(rec["prompt"])
    return {"id": rid, "expert": expert, "domain": rec.get("domain"), "subdomain": rec.get("subdomain"),
            "messages": msgs, "prompt": counter.render_prompt(msgs, pool["thinking"]), "thinking": pool["thinking"],
            "verifier": {"type": vt, **ver}, "split": rec["build"]["split"], "license": rec.get("license")}


def render_build_report(r: Dict[str, Any]) -> str:
    L = [f"# Build report{' (naive variant)' if r['naive'] else ''}", ""]
    if r.get("benchmarks"):
        L += ["Decontamination benchmarks (13-gram hashes): " + ", ".join(f"{k} ({v:,})" for k, v in r["benchmarks"].items()), ""]
    L += ["| pool | read | too long | not shortest / dup | test | validation | contaminated | train items | train tokens |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, v in r["pools"].items():
        c = v["counts"]
        L.append(f"| {k} | {c.get('read', 0)} | {c.get('too_many_tokens', 0) + c.get('prompt_too_many_tokens', 0)} | "
                 f"{c.get('not_shortest_for_problem', 0) + c.get('duplicate_problem', 0)} | {v.get('test_items', 0)} | "
                 f"{v.get('validation_items', 0)} | {sum((v.get('contaminated') or {}).values())} | "
                 f"{v.get('train_items', 0)} | {v.get('train_tokens', 0):,} |")
    L += ["", "## Token-length survival (share of items at or under each length)", ""]
    for k, v in r["pools"].items():
        L.append(f"- **{k}**: " + ", ".join(f"{t}: {s}" for t, s in (v.get("token_survival") or {}).items()))
    L += ["", "## Contamination hits (train items dropped)", ""]
    for k, v in r["pools"].items():
        if v.get("contaminated"):
            L.append(f"- **{k}**: " + ", ".join(f"{a}: {b}" for a, b in v["contaminated"].items()))
    L += ["", "## Train strata", ""]
    for k, v in r["pools"].items():
        L.append(f"- **{k}**: " + ", ".join(f"{a}: {b}" for a, b in list((v.get("train_strata") or {}).items())[:12]))
    if r["warnings"]:
        L += ["", "## Warnings", *[f"- {w}" for w in r["warnings"]]]
    return "\n".join(L) + "\n"
