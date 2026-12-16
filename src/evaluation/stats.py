"""avg@k, pass@k, bootstrap confidence intervals and paired comparisons over scored.jsonl files."""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Iterable


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021) from n samples with c correct."""
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


def item_scores(rows: Iterable[dict[str, Any]], k_values: tuple[int, ...] = (1,)) -> dict[str, dict[str, float]]:
    out = {}
    for r in rows:
        sc = [s.get("score", 0.0) for s in r["samples"]]
        n, c = len(sc), sum(1 for x in sc if x >= 1.0)
        d = {"avg": sum(sc) / n if n else 0.0, "correct_rate": c / n if n else 0.0,
             "trunc_rate": sum(1 for s in r["samples"] if s.get("finish_reason") == "length") / n if n else 0.0,
             "mean_tokens": sum(s.get("n_tokens", 0) for s in r["samples"]) / n if n else 0.0}
        for k in k_values:
            if k <= n:
                d[f"pass@{k}"] = pass_at_k(n, c, k)
        d["_group"] = r.get("subdomain") or "all"
        out[r["id"]] = d
    return out


def bootstrap_ci(values: list[float], iters: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(alpha / 2 * iters)], means[min(iters - 1, int((1 - alpha / 2) * iters))]


def summarize(rows: list[dict[str, Any]], k_values: tuple[int, ...] = (1, 4, 8), iters: int = 2000,
              seed: int = 0) -> dict[str, Any]:
    per = item_scores(rows, k_values)
    metrics = sorted({m for d in per.values() for m in d if not m.startswith("_")})
    res: dict[str, Any] = {"n_items": len(per), "k": len(rows[0]["samples"]) if rows else 0}
    for m in metrics:
        vals = [d[m] for d in per.values() if m in d]
        lo, hi = bootstrap_ci(vals, iters, seed=seed)
        res[m] = {"mean": sum(vals) / len(vals), "ci95": [lo, hi]}
    groups = defaultdict(list)
    for d in per.values():
        groups[d["_group"]].append(d["avg"])
    res["by_group_avg"] = {g: {"n": len(v), "mean": sum(v) / len(v)} for g, v in sorted(groups.items())}
    return res


def paired_bootstrap(a: dict[str, dict[str, float]], b: dict[str, dict[str, float]], metric: str = "avg",
                     iters: int = 5000, seed: int = 0) -> dict[str, Any]:
    """B - A on the items both arms were scored on; p = share of resamples where the sign flips."""
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("no shared items between the two score files")
    diffs = [b[i][metric] - a[i][metric] for i in ids]
    n = len(diffs)
    obs = sum(diffs) / n
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    flip = sum(1 for x in boots if (x <= 0 if obs > 0 else x >= 0)) / iters
    return {"metric": metric, "n_shared": n, "diff": obs, "ci95": [boots[int(0.025 * iters)], boots[int(0.975 * iters)]],
            "p_two_sided": min(1.0, 2 * flip)}
