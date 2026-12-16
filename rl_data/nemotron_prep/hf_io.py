"""Hugging Face access: revision pinning, license discovery, streamed row iteration.

Two load modes
  auto      datasets.load_dataset(streaming=True) per (config, split)
  per_file  each data file is loaded on its own with its own schema. Needed when files in one
            repo have different columns (the Nemotron-SFT-Math-v4 viewer reports a CastError).
"""
from __future__ import annotations

import fnmatch
import math
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

DATA_EXTS = (".jsonl", ".json", ".jsonl.gz", ".json.gz", ".parquet")


@dataclass
class SourceMeta:
    repo: str
    revision: str
    license: str
    license_source: str          # config | dataset_card | unresolved
    license_name: Optional[str] = None
    license_link: Optional[str] = None
    gated: Any = None
    files: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["n_files"] = len(d.pop("files"))
        d["license_flags"] = license_flags(self.license)
        return d


def license_flags(lic: str) -> List[str]:
    """Coarse flags so restrictions are surfaced in provenance and the report."""
    l = (lic or "").lower()
    flags: List[str] = []
    if not l or l in ("unknown", "unresolved"):
        flags.append("unknown_license")
    if "other" in l or "custom" in l or "nvidia" in l:
        flags.append("custom_or_other_terms")
    if re.search(r"(^|[-_ :])sa([-_ .]|$)|share.?alike", l):
        flags.append("share_alike")
    if re.search(r"(^|[-_ :])nc([-_ .]|$)|non.?commercial", l):
        flags.append("non_commercial")
    if re.search(r"(^|[-_ :])nd([-_ .]|$)|no.?deriv", l):
        flags.append("no_derivatives")
    return flags


def resolve_source_meta(src: Dict[str, Any], token: Optional[str]) -> SourceMeta:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.dataset_info(src["hf_id"], revision=src.get("revision"))
    revision = info.sha
    card: Dict[str, Any] = {}
    if info.card_data is not None:
        try:
            card = info.card_data.to_dict()
        except Exception:
            card = {}
    lic = card.get("license")
    if isinstance(lic, list):
        lic = "+".join(map(str, lic))
    lic_name, lic_link = card.get("license_name"), card.get("license_link")
    if src.get("license_override"):
        license_, source = src["license_override"], "config"
    elif lic:
        license_, source = str(lic), "dataset_card"
        if license_.lower() == "other" and lic_name:
            license_ = f"other:{lic_name}"
    else:
        license_, source = "unknown", "unresolved"
    files: List[str] = []
    if src["load_mode"] == "per_file":
        files = sorted(api.list_repo_files(src["hf_id"], repo_type="dataset", revision=revision))
    return SourceMeta(src["hf_id"], revision, license_, source, lic_name, lic_link,
                      getattr(info, "gated", None), files)


def _select_files(src: Dict[str, Any], meta: SourceMeta) -> List[str]:
    files = [f for f in meta.files if f.lower().endswith(DATA_EXTS)]
    inc, exc = src.get("file_globs"), src.get("exclude_globs") or []
    if inc:
        files = [f for f in files if any(fnmatch.fnmatch(f, g) for g in inc)]
    files = [f for f in files if not any(fnmatch.fnmatch(f, g) for g in exc)]
    return sorted(files)


RowCtx = Dict[str, Any]
OnError = Callable[[str, Exception], None]


def iter_rows(src: Dict[str, Any], run: Dict[str, Any], meta: SourceMeta, token: Optional[str],
              limit: Optional[int], on_error: OnError) -> Iterator[Tuple[Dict[str, Any], RowCtx]]:
    if src["load_mode"] == "per_file":
        yield from _iter_per_file(src, run, meta, token, limit, on_error)
    else:
        yield from _iter_auto(src, run, meta, token, limit, on_error)


def _iter_auto(src, run, meta, token, limit, on_error):
    from datasets import get_dataset_split_names, load_dataset

    cfgs = src["configs"] or [None]
    total = 0
    for cfg in cfgs:
        splits = src["splits"]
        if not splits:
            try:
                splits = get_dataset_split_names(src["hf_id"], cfg, revision=meta.revision, token=token)
            except Exception:
                splits = ["train"]
        cap = math.ceil(limit / (len(cfgs) * len(splits))) if limit else None
        for split in splits:
            try:
                ds = load_dataset(src["hf_id"], name=cfg, split=split, streaming=run["streaming"],
                                  revision=meta.revision, token=token)
                n = 0
                for i, row in enumerate(ds):
                    yield row, {"config": cfg, "split": split, "file": None, "index": i}
                    n += 1
                    total += 1
                    if (cap and n >= cap) or (limit and total >= limit):
                        break
            except Exception as e:  # e.g. schema CastError -> tell the user to use per_file
                on_error(f"{cfg}/{split}", e)
            if limit and total >= limit:
                return


def _iter_per_file(src, run, meta, token, limit, on_error):
    from datasets import load_dataset

    files = _select_files(src, meta)
    if not files:
        on_error("file listing", RuntimeError("no data files matched (check file_globs)"))
        return
    cap = None
    if limit:
        files = files[: run["sample_max_files"]]
        cap = math.ceil(limit / len(files))
    total = 0
    for f in files:
        try:
            builder = "parquet" if f.lower().endswith(".parquet") else "json"
            path = f"hf://datasets/{src['hf_id']}@{meta.revision}/{f}"
            ds = load_dataset(builder, data_files=path, split="train", streaming=True, token=token)
            n = 0
            for i, row in enumerate(ds):
                yield row, {"config": None, "split": None, "file": f, "index": i}
                n += 1
                total += 1
                if (cap and n >= cap) or (limit and total >= limit):
                    break
        except Exception as e:
            on_error(f, e)
        if limit and total >= limit:
            return
