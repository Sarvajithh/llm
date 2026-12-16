"""Experiment configs: YAML files with `extends:` inheritance, dotted overrides and {placeholders}.

Every run is identified by (expert, arm, seed) and writes to runs/<expert>/<arm>/s<seed>/.
String values may use {expert}, {arm}, {seed}, {runs}, {data}, {run_dir}; they are filled in after merging.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

STAGES = ("sft", "dpo", "grpo", "eval")


def deep_merge(base: dict[str, Any], over: dict[str, Any] | None) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_chain(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular extends: {' -> '.join(map(str, seen + (path,)))}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return deep_merge(_load_chain(path.parent / parent, seen + (path,)), raw)


def parse_override(item: str) -> tuple[list[str], Any]:
    if "=" not in item:
        raise ValueError(f"override must be key.path=value, got {item!r}")
    key, value = item.split("=", 1)
    return key.split("."), yaml.safe_load(value)


def set_path(cfg: dict[str, Any], keys: list[str], value: Any) -> None:
    cur = cfg
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


class _KeepUnknown(dict):
    def __missing__(self, key):
        return "{" + key + "}"


def _fill(value: Any, ctx: dict[str, Any]) -> Any:
    if isinstance(value, str) and "{" in value:
        try:
            return value.format_map(_KeepUnknown(ctx))   # unknown keys (e.g. {split}) stay for later
        except (IndexError, ValueError):
            return value          # e.g. a literal brace in a prompt
    if isinstance(value, dict):
        return {k: _fill(v, ctx) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, ctx) for v in value]
    return value


def load_config(path: str | Path, overrides: list[str] | None = None, seed: int | None = None) -> dict[str, Any]:
    cfg = _load_chain(Path(path))
    for item in overrides or []:
        keys, value = parse_override(item)
        set_path(cfg, keys, value)
    if seed is not None:
        cfg["seed"] = seed
    for key in ("expert", "arm", "stage"):
        if not cfg.get(key):
            raise ValueError(f"{path}: `{key}` is required")
    if cfg["stage"] not in STAGES:
        raise ValueError(f"{path}: stage must be one of {STAGES}")
    paths = cfg.setdefault("paths", {})
    ctx = {"expert": cfg["expert"], "arm": cfg["arm"], "seed": cfg.get("seed", 1),
           "runs": paths.get("runs", "runs"), "data": paths.get("data", "rl_data/data/experts")}
    ctx["run_dir"] = str(Path(ctx["runs"]) / cfg["expert"] / cfg["arm"] / f"s{ctx['seed']}")
    cfg = _fill(cfg, ctx)
    cfg["run_dir"] = ctx["run_dir"]
    cfg["config_path"] = str(path)
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]


def save_resolved(cfg: dict[str, Any], run_dir: str | Path) -> Path:
    d = Path(run_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / "config.resolved.yaml"
    p.write_text(yaml.safe_dump({**cfg, "config_hash": config_hash(cfg)}, sort_keys=False), encoding="utf-8")
    return p
