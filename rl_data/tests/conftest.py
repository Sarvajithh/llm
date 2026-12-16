"""Offline pipeline harness: HF metadata and row iteration are replaced by in-memory fakes."""
import json
from pathlib import Path

import pytest

from nemotron_prep import pipeline as pl
from nemotron_prep.config import load_config_dict
from nemotron_prep.hf_io import SourceMeta


@pytest.fixture
def run_pipeline(tmp_path, monkeypatch):
    """run_pipeline(sources, rows_by_source, extraction=None, resolver=None, run=None) -> (Pipeline, out_dir)."""

    def _run(sources, rows_by_source, extraction=None, resolver=None, run=None, only=None, resume=False,
             out=None):
        out = Path(out or tmp_path / "out")
        cfg = load_config_dict({"run": {"output_dir": str(out), "dedup_backend": "sqlite", "progress_every": 0,
                                        **(run or {})},
                                "extraction": extraction or {}, "sources": sources})
        monkeypatch.setattr(pl, "resolve_source_meta",
                            lambda src, token, log=None: SourceMeta(src["hf_id"], "rev0", "cc-by-4.0", "dataset_card"))

        def fake_iter(src, run_cfg, meta, token, limit, on_error, units=None, on_unit_done=None):
            rows = rows_by_source[src["name"]]
            for i, row in enumerate(rows):
                yield row, {"config": None, "split": "train", "file": None, "index": i, "unit": "None/train"}

        monkeypatch.setattr(pl, "iter_rows", fake_iter)
        p = pl.Pipeline(cfg, resume=resume)
        if resolver is not None:
            p.resolver = resolver
        p.run(only)
        return p, out

    return _run


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
