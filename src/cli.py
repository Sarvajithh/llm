"""Post-training CLI: python -m src.cli <command> ...

  train          -c CFG [--seed N] [--set key=val ...]   SFT / DPO / GRPO, chosen by the config's `stage`
  sample         -c CFG --prompts F... --out F [--adapter DIR] [--k N] [--limit N]
  score          -c CFG --samples F --out F                (math-verify / Docker sandbox)
  passrate       --scored F --out F [--lo 0.125 --hi 0.875] GRPO prompt filter
  rft            --scored F --out F [--per-prompt 1 --max-tokens N]
  dpo-pairs      --scored F --out F [--pairs 2 --max-tokens 4096]
  eval           -c CFG [--adapter DIR] [--split test]     sample k + score + avg@k with CIs
  compare        --a SCORED --b SCORED [--metric avg]      paired bootstrap B - A
  lm-eval        -c CFG [--adapter DIR] [--dry-run]
  prepare-pissa  -c CFG --out DIR
  merge          --base M --adapter DIR --out DIR ;  gguf --llama-cpp DIR --hf DIR --out F
Configs: configs/experiments/<expert>/<arm>.yaml (see README "Post-training").
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.config import load_config, save_resolved
from src.data import iter_jsonl, read_jsonl


def _cfg(a):
    return load_config(a.config, a.set, a.seed)


def _adapter(cfg, given):
    """--adapter, else the config's `adapter`, else this arm's own trained adapter (eval-only arms: none)."""
    ad = given if given is not None else cfg.get("adapter")
    if ad is None and cfg["stage"] != "eval":
        ad = str(Path(cfg["run_dir"]) / "adapter")
    return None if ad in (None, "", "none") else ad


def _add_cfg(p):
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--seed", type=int)
    p.add_argument("--set", action="append", default=[], metavar="key.path=value")


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(prog="src.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("train"); _add_cfg(p); p.add_argument("--resume", default=None)
    p = sub.add_parser("sample"); _add_cfg(p)
    p.add_argument("--prompts", nargs="+", required=True); p.add_argument("--out", required=True)
    p.add_argument("--adapter"); p.add_argument("--k", type=int); p.add_argument("--limit", type=int)
    p.add_argument("--max-tokens", type=int); p.add_argument("--temperature", type=float)
    p = sub.add_parser("score"); _add_cfg(p); p.add_argument("--samples", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("passrate"); p.add_argument("--scored", required=True); p.add_argument("--out", required=True)
    p.add_argument("--lo", type=float, default=0.125); p.add_argument("--hi", type=float, default=0.875)
    p.add_argument("--use", default="pass_rate", choices=["pass_rate", "mean_score"])
    p = sub.add_parser("rft"); p.add_argument("--scored", required=True); p.add_argument("--out", required=True)
    p.add_argument("--per-prompt", type=int, default=1); p.add_argument("--max-tokens", type=int)
    p = sub.add_parser("dpo-pairs"); p.add_argument("--scored", required=True); p.add_argument("--out", required=True)
    p.add_argument("--pairs", type=int, default=2); p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--min-margin", type=float, default=0.5)
    p = sub.add_parser("eval"); _add_cfg(p); p.add_argument("--adapter"); p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int)
    p = sub.add_parser("compare"); p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--metric", default="avg")
    p = sub.add_parser("lm-eval"); _add_cfg(p); p.add_argument("--adapter"); p.add_argument("--dry-run", action="store_true")
    p = sub.add_parser("prepare-pissa"); _add_cfg(p); p.add_argument("--out", required=True)
    p = sub.add_parser("merge"); p.add_argument("--base", required=True); p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True); p.add_argument("--chat-template-from")
    p = sub.add_parser("gguf"); p.add_argument("--llama-cpp", required=True); p.add_argument("--hf", required=True)
    p.add_argument("--out", required=True); p.add_argument("--quantization", default="Q4_K_M")
    a = ap.parse_args(argv)

    if a.cmd == "train":
        cfg = _cfg(a)
        cfg["resume"] = a.resume
        stage = cfg["stage"]
        if stage == "sft":
            from src.training.sft import run_sft as fn
        elif stage == "dpo":
            from src.training.dpo import run_dpo as fn
        elif stage == "grpo":
            from src.training.grpo import run_grpo as fn
        else:
            print(f"stage {stage!r} is not a training stage (use `eval`)", file=sys.stderr)
            return 2
        print(f"adapter saved: {fn(cfg)}")
        return 0

    if a.cmd == "sample":
        from src.generation.sample import sample
        cfg = _cfg(a)
        ov = {k: v for k, v in {"k": a.k, "max_tokens": a.max_tokens, "temperature": a.temperature}.items() if v is not None}
        sample(cfg, a.prompts, a.out, a.adapter, ov, a.limit)
        return 0

    if a.cmd == "score":
        from src.generation.select import score_file
        from src.rewards import Scorer
        cfg = _cfg(a)
        n = score_file(a.samples, a.out, Scorer(cfg.get("sandbox")))
        print(f"scored {n} prompts -> {a.out}")
        return 0

    if a.cmd in ("passrate", "rft", "dpo-pairs"):
        from src.generation import select
        rows = iter_jsonl(a.scored)
        if a.cmd == "passrate":
            out = select.passrate_filter(rows, a.lo, a.hi, a.use)
        elif a.cmd == "rft":
            out = select.rft_rows(rows, a.per_prompt, a.max_tokens)
        else:
            out = select.dpo_pairs(rows, a.pairs, a.max_tokens, a.seed, a.min_margin)
        print(f"{select.write(a.out, out)} rows -> {a.out}")
        return 0

    if a.cmd == "eval":
        from src.evaluation.stats import summarize
        from src.generation.sample import sample
        from src.generation.select import score_file
        from src.rewards import Scorer
        cfg = _cfg(a)
        ev = cfg["eval"]
        adapter = _adapter(cfg, a.adapter)
        d = Path(cfg["run_dir"]) / f"eval_{a.split}"
        save_resolved(cfg, d)
        prompts = [p.replace("{split}", a.split) for p in ev["prompts"]]
        samples = sample(cfg, prompts, d / "samples.jsonl", adapter,
                         {k: ev[k] for k in ("k", "temperature", "top_p", "max_tokens") if k in ev}, a.limit)
        score_file(samples, d / "scored.jsonl", Scorer(cfg.get("sandbox")))
        res = summarize(read_jsonl(d / "scored.jsonl"), tuple(ev.get("pass_k", (1, 4, 8))), seed=cfg.get("seed", 1))
        res.update({"adapter": adapter, "split": a.split, "expert": cfg["expert"], "arm": cfg["arm"], "seed": cfg.get("seed")})
        (d / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps({k: res[k] for k in ("n_items", "avg", "correct_rate") if k in res}, indent=2))
        return 0

    if a.cmd == "compare":
        from src.evaluation.stats import item_scores, paired_bootstrap
        res = paired_bootstrap(item_scores(read_jsonl(a.a)), item_scores(read_jsonl(a.b)), a.metric)
        print(json.dumps(res, indent=2))
        return 0

    if a.cmd == "lm-eval":
        from src.evaluation.lmeval import run_lm_eval
        cfg = _cfg(a)
        adapter = _adapter(cfg, a.adapter)
        return run_lm_eval(cfg, adapter, Path(cfg["run_dir"]) / "lm_eval", a.dry_run)

    if a.cmd == "prepare-pissa":
        from src.training.backend import prepare_pissa
        prepare_pissa(_cfg(a), a.out)
        return 0

    if a.cmd == "merge":
        from src.export import merge_adapter
        merge_adapter(a.base, a.adapter, a.out, a.chat_template_from)
        return 0

    if a.cmd == "gguf":
        from src.export import export_gguf
        print(export_gguf(a.llama_cpp, a.hf, a.out, a.quantization))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
