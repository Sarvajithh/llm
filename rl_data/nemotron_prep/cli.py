"""CLI.

  python -m nemotron_prep.cli inspect  -c configs/default.yaml [--source NAME] [--n 200]
  python -m nemotron_prep.cli run      -c configs/default.yaml [--sample 200] [--sources a,b] [--out DIR] [--format parquet]
  python -m nemotron_prep.cli validate --dir out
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
    pr.add_argument("--sources", default=None, help="comma-separated source names")
    pr.add_argument("--out", default=None)
    pr.add_argument("--format", choices=["jsonl", "parquet"], default=None)

    pv = sub.add_parser("validate", help="re-validate written output")
    pv.add_argument("--dir", required=True)

    a = ap.parse_args(argv)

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
    only = a.sources.split(",") if a.sources else None
    stats = Pipeline(cfg).run(only)
    print(f"done. report: {os.path.join(cfg['run']['output_dir'], 'report.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
