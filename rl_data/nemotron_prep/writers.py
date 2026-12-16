"""Output writers. Layout:  <out>/<stage>/<domain>/part-00000.jsonl[.gz] | .parquet

JSONL keeps nested fields as JSON. Parquet is written incrementally in row groups of
run.parquet_row_group_rows (default 2,000), so a 50k-row shard is never held in memory. Parquet stores EVERY column as string, with non-string values
(prompt as messages, verifier_metadata, provenance) JSON-encoded, because verifier payloads are
heterogeneous and cannot share one Arrow struct schema. Decode with json.loads.
"""
from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .utils import json_default


def _next_shard_index(directory: Path) -> int:
    idx = [int(p.name[5:10]) for p in directory.glob("part-*") if p.name[5:10].isdigit()]
    return max(idx) + 1 if idx else 0


class _Sink:
    def __init__(self, directory: Path, fmt: str, compress: bool, shard_size: int,
                 row_group_rows: int = 2_000, resume: bool = False):
        self.dir, self.fmt, self.compress, self.shard_size = directory, fmt, compress, shard_size
        self.row_group_rows = max(1, row_group_rows)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.idx = _next_shard_index(self.dir) if resume else 0   # resume never overwrites earlier shards
        self.n_in_shard = 0
        self.total = 0
        self._fh = None
        self._pq = None
        self._keys = None
        self._buf = []

    def _path(self) -> Path:
        ext = ".parquet" if self.fmt == "parquet" else (".jsonl.gz" if self.compress else ".jsonl")
        return self.dir / f"part-{self.idx:05d}{ext}"

    def write(self, rec: Dict[str, Any]) -> None:
        if self.fmt == "jsonl":
            if self._fh is None:
                p = self._path()
                self._fh = gzip.open(p, "wt", encoding="utf-8") if self.compress else open(p, "w", encoding="utf-8")
            self._fh.write(json.dumps(rec, ensure_ascii=False, default=json_default) + "\n")
        else:
            row = {k: (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=json_default))
                   for k, v in rec.items()}
            if self._keys is None:
                self._keys = list(row.keys())
            elif set(row) != set(self._keys):
                raise ValueError(f"parquet schema drift: {sorted(row)} vs {sorted(self._keys)}")
            self._buf.append(row)
            if len(self._buf) >= self.row_group_rows:   # one row group; the shard is never held in memory
                self._flush_parquet()
        self.n_in_shard += 1
        self.total += 1
        if self.n_in_shard >= self.shard_size:
            self._rotate()

    def _flush_parquet(self) -> None:
        if not self._buf:
            return
        import pyarrow as pa
        import pyarrow.parquet as pq
        schema = pa.schema([(k, pa.string()) for k in self._keys])
        if self._pq is None:
            self._pq = pq.ParquetWriter(str(self._path()), schema)
        self._pq.write_table(pa.Table.from_pylist(self._buf, schema=schema))
        self._buf = []

    def _rotate(self) -> None:
        self._close_current()
        self.idx += 1
        self.n_in_shard = 0

    def _close_current(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self.fmt == "parquet":
            self._flush_parquet()
            if self._pq is not None:
                self._pq.close()
                self._pq = None

    def close(self) -> None:
        self._close_current()


class OutputWriter:
    def __init__(self, root: Path, fmt: str, compress: bool, shard_size: int,
                 row_group_rows: int = 2_000, resume: bool = False):
        self.root, self.fmt, self.compress, self.shard_size = root, fmt, compress, shard_size
        self.row_group_rows, self.resume = row_group_rows, resume
        self._sinks: Dict[Tuple[str, str], _Sink] = {}
        self._plain: Dict[str, Any] = {}

    def write(self, stage: str, group: str, rec: Dict[str, Any]) -> None:
        key = (stage, group)
        if key not in self._sinks:
            self._sinks[key] = _Sink(self.root / stage / group, self.fmt, self.compress, self.shard_size,
                                     self.row_group_rows, self.resume)
        self._sinks[key].write(rec)

    def append_jsonl(self, rel: str, obj: Dict[str, Any]) -> None:
        """Unsharded plain JSONL (rejection samples, quarantine) regardless of run.format."""
        if rel not in self._plain:
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            self._plain[rel] = open(p, "a" if self.resume else "w", encoding="utf-8")
        fh = self._plain[rel]
        fh.write(json.dumps(obj, ensure_ascii=False, default=json_default) + "\n")
        fh.flush()          # rejection/quarantine samples survive a crash

    def close(self) -> None:
        for s in self._sinks.values():
            s.close()
        for fh in self._plain.values():
            fh.close()
