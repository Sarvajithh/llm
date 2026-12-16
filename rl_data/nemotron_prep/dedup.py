"""Exact deduplication with an on-disk (SQLite) or in-memory backend.

Keys are 16-byte blake2b digests, so memory/disk cost is independent of text length.
Near-duplicate detection (MinHash/embedding) is intentionally out of scope; see README.
"""
from __future__ import annotations

import hashlib
import os
import sqlite3
from pathlib import Path
from typing import Dict, Optional, Tuple


def _digest(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8", "replace"), digest_size=16).digest()


class Deduper:
    def __init__(self, backend: str, path: Path, fresh: bool = True):
        self.backend = backend
        self._ops = 0
        if backend == "sqlite":
            path.parent.mkdir(parents=True, exist_ok=True)
            if fresh and path.exists():
                os.remove(path)          # fresh state per run -> reproducible; kept on `run --resume`
            self.con = sqlite3.connect(str(path))
            self.con.execute("PRAGMA journal_mode=OFF")
            self.con.execute("PRAGMA synchronous=OFF")
            self.con.execute("CREATE TABLE IF NOT EXISTS seen(ns TEXT, k BLOB, aux TEXT, PRIMARY KEY(ns,k)) WITHOUT ROWID")
            self.con.execute("CREATE TABLE IF NOT EXISTS counts(ns TEXT, k BLOB, n INTEGER, PRIMARY KEY(ns,k)) WITHOUT ROWID")
        elif backend == "memory":
            self._seen: Dict[Tuple[str, bytes], Optional[str]] = {}
            self._counts: Dict[Tuple[str, bytes], int] = {}
        else:
            raise ValueError(backend)

    def _tick(self) -> None:
        self._ops += 1
        if self.backend == "sqlite" and self._ops % 20_000 == 0:
            self.con.commit()

    def check_and_add(self, ns: str, key: str, aux: Optional[str] = None) -> Tuple[bool, bool]:
        """-> (is_duplicate, aux_differs_from_first_seen)."""
        k = _digest(key)
        self._tick()
        if self.backend == "memory":
            if (ns, k) in self._seen:
                return True, self._seen[(ns, k)] != aux
            self._seen[(ns, k)] = aux
            return False, False
        cur = self.con.execute("INSERT OR IGNORE INTO seen VALUES(?,?,?)", (ns, k, aux))
        if cur.rowcount == 1:
            return False, False
        row = self.con.execute("SELECT aux FROM seen WHERE ns=? AND k=?", (ns, k)).fetchone()
        return True, (row[0] != aux)

    def bump(self, ns: str, key: str) -> int:
        """Increment and return the counter for `key` (used for per-prompt caps)."""
        k = _digest(key)
        self._tick()
        if self.backend == "memory":
            self._counts[(ns, k)] = self._counts.get((ns, k), 0) + 1
            return self._counts[(ns, k)]
        self.con.execute("INSERT INTO counts VALUES(?,?,1) ON CONFLICT(ns,k) DO UPDATE SET n=n+1", (ns, k))
        return self.con.execute("SELECT n FROM counts WHERE ns=? AND k=?", (ns, k)).fetchone()[0]

    def commit(self) -> None:
        if self.backend == "sqlite":
            self.con.commit()

    def close(self) -> None:
        if self.backend == "sqlite":
            self.con.commit()
            self.con.close()
