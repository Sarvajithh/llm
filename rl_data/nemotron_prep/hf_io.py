"""Hugging Face access: revision pinning, license discovery, streamed row iteration.

Two load modes
  auto      datasets.load_dataset(streaming=True) per (config, split). A stream that breaks with a
            transient error is reopened and the rows already yielded are skipped.
  per_file  each data file is read on its own with its own schema. Needed when files in one repo have
            different columns (the Nemotron-SFT-Math-v4 viewer reports a CastError). Full runs download
            each file with hf_hub_download (resumable, retried with backoff) and read the local copy;
            sample runs stream the first rows instead (run.per_file_download: auto | always | never).
"""
from __future__ import annotations

import fnmatch
import gzip
import json
import math
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from . import netretry
from .netretry import backoff_delays, is_transient, with_retry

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


def _card(info: Any) -> Dict[str, Any]:
    if getattr(info, "card_data", None) is not None:
        try:
            return info.card_data.to_dict()
        except Exception:
            return {}
    return {}


def read_card_license(info: Any) -> Tuple[Optional[str], Optional[str]]:
    """-> (license string or None, license_name) from a DatasetInfo's card."""
    card = _card(info)
    lic = card.get("license")
    if isinstance(lic, list):
        lic = "+".join(map(str, lic))
    lic_name = card.get("license_name")
    if lic and str(lic).lower() == "other" and lic_name:
        lic = f"other:{lic_name}"
    return (str(lic) if lic else None), lic_name


def resolve_source_meta(src: Dict[str, Any], token: Optional[str], log=None) -> SourceMeta:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = with_retry(lambda: api.dataset_info(src["hf_id"], revision=src.get("revision")),
                      f"dataset_info {src['hf_id']}", log=log)
    revision = info.sha
    card = _card(info)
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
        files = sorted(with_retry(lambda: api.list_repo_files(src["hf_id"], repo_type="dataset", revision=revision),
                                  f"list_repo_files {src['hf_id']}", log=log))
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
Units = Optional[Dict[str, int]]     # resume: unit key -> rows already read (skipped); None = all units

STREAM_REOPEN_ATTEMPTS = 6


def _log(msg: str) -> None:
    print(msg, flush=True)


def iter_rows(src: Dict[str, Any], run: Dict[str, Any], meta: SourceMeta, token: Optional[str],
              limit: Optional[int], on_error: OnError, units: Units = None) -> Iterator[Tuple[Dict[str, Any], RowCtx]]:
    """Yield (row, ctx). ctx["unit"] names the file (per_file) or "<config>/<split>" (auto) and ctx["index"]
    is the absolute row position inside that unit, so a failed unit can be resumed by skipping rows.
    Every on_error call means one unit could not be read to the end (after retries)."""
    if src["load_mode"] == "per_file":
        yield from _iter_per_file(src, run, meta, token, limit, on_error, units)
    else:
        yield from _iter_auto(src, run, meta, token, limit, on_error, units)


def _wanted(unit: str, units: Units) -> bool:
    return units is None or "*" in units or unit in units


def resilient_stream(open_fn: Callable[[], Any], what: str, skip: int = 0,
                     attempts: int = STREAM_REOPEN_ATTEMPTS) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Iterate a streaming dataset; if the stream breaks with a transient error, reopen it and skip
    the rows already yielded instead of ending the unit. Yields (absolute_index, row)."""
    pos, failures = skip, 0
    delays = list(backoff_delays(attempts))
    while True:
        try:
            ds = open_fn()
            if pos:
                ds = ds.skip(pos)
            for row in ds:
                yield pos, row
                pos += 1
                failures = 0                 # progress resets the budget
            return
        except Exception as e:
            if failures >= attempts - 1 or not is_transient(e):
                raise
            _log(f"[stream] {what}: {type(e).__name__}: {str(e)[:160]} -> reopening at row {pos} "
                 f"(retry {failures + 1}/{attempts - 1}, sleep {delays[failures]:.1f}s)")
            netretry.SLEEP(delays[failures])
            failures += 1


def _iter_auto(src, run, meta, token, limit, on_error, units):
    from datasets import get_dataset_split_names, load_dataset

    cfgs = src["configs"] or [None]
    total = 0
    for cfg in cfgs:
        splits = src["splits"]
        if not splits:
            try:
                splits = with_retry(lambda: get_dataset_split_names(src["hf_id"], cfg, revision=meta.revision, token=token),
                                    f"split names {src['hf_id']}", log=_log)
            except Exception:
                splits = ["train"]
        cap = math.ceil(limit / (len(cfgs) * len(splits))) if limit else None
        for split in splits:
            unit = f"{cfg}/{split}"
            if not _wanted(unit, units):
                continue
            skip = (units or {}).get(unit, 0)
            opener = lambda cfg=cfg, split=split: load_dataset(src["hf_id"], name=cfg, split=split, streaming=run["streaming"],
                                                               revision=meta.revision, token=token)
            try:
                n = 0
                for i, row in resilient_stream(opener, f"{src['hf_id']} {unit}", skip):
                    yield row, {"config": cfg, "split": split, "file": None, "index": i, "unit": unit}
                    n += 1
                    total += 1
                    if (cap and n >= cap) or (limit and total >= limit):
                        break
            except Exception as e:  # e.g. schema CastError -> tell the user to use per_file
                on_error(unit, e)
            if limit and total >= limit:
                return


def _read_local(path: str) -> Iterator[Dict[str, Any]]:
    """Rows of a downloaded data file, read incrementally (no full-file load for parquet/jsonl)."""
    low = path.lower()
    if low.endswith(".parquet"):
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2_000):
            yield from batch.to_pylist()
        return
    op = gzip.open if low.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        first = ""
        while not first.strip():
            first = fh.readline()
            if not first:
                return
        if low.endswith((".json", ".json.gz")) and first.lstrip().startswith("["):
            data = json.loads(first + fh.read())          # a JSON array file has to be loaded whole
            yield from (r for r in data if isinstance(r, dict))
            return
        yield json.loads(first)
        for line in fh:
            if line.strip():
                yield json.loads(line)


def _iter_per_file(src, run, meta, token, limit, on_error, units):
    files = _select_files(src, meta)
    if not files:
        on_error("file listing", RuntimeError("no data files matched (check file_globs)"))
        return
    cap = None
    if limit:
        files = files[: run["sample_max_files"]]
        cap = math.ceil(limit / len(files))
    mode = run.get("per_file_download", "auto")
    download = mode == "always" or (mode == "auto" and not limit)
    total = 0
    for f in files:
        if not _wanted(f, units):
            continue
        skip = (units or {}).get(f, 0)
        try:
            if download:
                rows = _downloaded_rows(src, meta, token, f, skip)
            else:   # sample mode: stream only the first rows instead of downloading multi-GB files
                builder = "parquet" if f.lower().endswith(".parquet") else "json"
                url = f"hf://datasets/{src['hf_id']}@{meta.revision}/{f}"
                from datasets import load_dataset
                rows = resilient_stream(lambda: load_dataset(builder, data_files=url, split="train", streaming=True,
                                                             token=token), f"{src['hf_id']}/{f}", skip)
            n = 0
            for i, row in rows:
                yield row, {"config": None, "split": None, "file": f, "index": i, "unit": f}
                n += 1
                total += 1
                if (cap and n >= cap) or (limit and total >= limit):
                    break
        except Exception as e:
            on_error(f, e)
        if limit and total >= limit:
            return


def _downloaded_rows(src, meta, token, f, skip):
    """hf_hub_download (resumes partial downloads, retried with backoff), then read from the local cache."""
    from huggingface_hub import hf_hub_download

    path = with_retry(lambda: hf_hub_download(src["hf_id"], f, repo_type="dataset", revision=meta.revision, token=token),
                      f"download {src['hf_id']}/{f}", log=_log)
    for i, row in enumerate(_read_local(path)):
        if i >= skip:
            yield i, row
