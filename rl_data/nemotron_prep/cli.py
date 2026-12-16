"""CLI.

  python -m nemotron_prep.cli inspect  -c configs/default.yaml [--source NAME] [--n 200]
  python -m nemotron_prep.cli run      -c configs/default.yaml [--sample 200] [--only a,b] [--out DIR] [--format parquet]
  python -m nemotron_prep.cli run      -c configs/default.yaml --resume [--only a,b]   # retry files_failed only
  python -m nemotron_prep.cli run      -c configs/default.yaml --naive --out out_naive          # N1 ablation input
  python -m nemotron_prep.cli build    -c configs/experts.yaml [--naive] [--expert math]       # per-expert splits
  python -m nemotron_prep.cli validate --dir out

Exit codes: run -> 0 ok, 2 if any file/unit failed after retries (unless --allow-partial);
            validate -> 1 on record problems or if report.json lists load errors / failed files.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .config import load_config
from .inspect_schema import inspect_source, write_schema_report
from .validate import validate_output_dir


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nemotron_prep")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inspect", help="sample rows and report real schemas + mapping coverage")
    pi.add_argument("-c", "--config", required=True)
    pi.add_argument("--source", action="append", help="source name (repeatable); default all")
    pi.add_argument("--n", type=int, default=200)
    pi.add_argument("--out", default=None, help="default: <run.output_dir>/schemas")

    pr = sub.add_parser("run", help="run the preprocessing pipeline")
    pr.add_argument("-c", "--config", required=True)
    pr.add_argument("--sample", type=int, default=None, help="small-sample test mode: rows per source")
    pr.add_argument("--only", "--sources", dest="only", default=None, help="comma-separated source names")
    pr.add_argument("--resume", action="store_true",
                    help="re-process only the sources/files listed in files_failed of the existing report.json, "
                         "keeping other outputs and the dedup DB")
    pr.add_argument("--allow-partial", action="store_true", help="exit 0 even if some files failed after retries")
    pr.add_argument("--naive", action="store_true", help="N1 ablation input: no quality filters, no dedup, no caps")

    pb = sub.add_parser("build", help="split / decontaminate / token-filter / sample per expert (after `run`)")
    pb.add_argument("-c", "--config", required=True, help="e.g. configs/experts.yaml")
    pb.add_argument("--naive", action="store_true", help="build the N1 naive-data variant from naive_input_dir")
    pb.add_argument("--expert", action="append", help="only this expert (repeatable)")
    pb.add_argument("--tokenizer", default=None, help="override build.tokenizer ('whitespace' for a dry run)")
    pb.add_argument("--allow-missing-benchmarks", action="store_true",
                    help="continue if a decontamination benchmark cannot be downloaded (listed in the report)")
    pb.add_argument("--allow-partial", action="store_true", help="exit 0 even if the input run had failed files")
    pr.add_argument("--out", default=None)
    pr.add_argument("--format", choices=["jsonl", "parquet"], default=None)

    pv = sub.add_parser("validate", help="re-validate written output")
    pv.add_argument("--dir", required=True)

    a = ap.parse_args(argv)

    if a.cmd == "build":
        from .build import Builder, load_build_config
        bcfg = load_build_config(a.config, {"tokenizer": a.tokenizer} if a.tokenizer else None)
        try:
            rep = Builder(bcfg, naive=a.naive, allow_missing_benchmarks=a.allow_missing_benchmarks,
                          only_experts=a.expert).run()
        except RuntimeError as e:
            print(str(e), file=sys.stderr)
            return 2
        out = bcfg["build"]["naive_output_dir" if a.naive else "output_dir"]
        print(f"done. report: {os.path.join(out, 'build_report.md')}")
        for w in rep["warnings"]:
            print(f"WARNING: {w}", file=sys.stderr)
        if any("files_failed" in w for w in rep["warnings"]) and not a.allow_partial:
            return 2
        return 0

    if a.cmd == "validate":
        res = validate_output_dir(a.dir)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    overrides = {"run": {}}
    if a.cmd == "run":
        if a.sample is not None:
            overrides["run"]["sample_per_source"] = a.sample
        if a.out:
            overrides["run"]["output_dir"] = a.out
        if a.format:
            overrides["run"]["format"] = a.format
        if a.naive:
            overrides["run"]["naive"] = True
    cfg = load_config(a.config, overrides)
    token = os.environ.get(cfg["run"]["hf_token_env"])

    if a.cmd == "inspect":
        out = a.out or os.path.join(cfg["run"]["output_dir"], "schemas")
        for src in cfg["sources"]:
            if a.source and src["name"] not in a.source:
                continue
            print(f"inspecting {src['name']} ...", flush=True)
            try:
                rep = inspect_source(src, cfg, token, a.n)
            except Exception as e:
                print(f"  FAILED: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            write_schema_report(rep, out)
            for w in rep["warnings"]:
                print(f"  WARNING: {w}")
        print(f"schema reports in {out}")
        return 0

    from .pipeline import Pipeline  # imported lazily so `inspect`/`validate` stay light
    only = [x.strip() for x in a.only.split(",") if x.strip()] if a.only else None
    if only:
        unknown = set(only) - {s["name"] for s in cfg["sources"]}
        if unknown:
            print(f"unknown source(s): {sorted(unknown)}", file=sys.stderr)
            return 2
    try:
        pipe = Pipeline(cfg, resume=a.resume)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    if a.resume and not pipe._resume_plan:
        print("nothing to resume: report.json lists no failed files")
    stats = pipe.run(only)
    print(f"done. report: {os.path.join(cfg['run']['output_dir'], 'report.md')}")
    if stats.files_failed:
        print(f"{len(stats.files_failed)} file(s)/unit(s) failed after retries:", file=sys.stderr)
        for f in stats.files_failed:
            print(f"  {f['source']}: {f['file']} (rows read {f.get('rows_read', 0)}): {f['error'][:160]}", file=sys.stderr)
        if not a.allow_partial:
            print("re-run with `run --resume` (or pass --allow-partial to accept a partial run)", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
