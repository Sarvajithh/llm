"""Writers: parquet row groups, crash-safe rejection/quarantine samples, resume never overwrites."""
import json

import pyarrow.parquet as pq

from nemotron_prep.writers import OutputWriter


def rec(i):
    return {"prompt": f"p{i}", "domain": "mathematics", "provenance": {"i": i}}


def test_parquet_written_in_row_groups(tmp_path):
    w = OutputWriter(tmp_path, "parquet", False, shard_size=5000, row_group_rows=2000)
    for i in range(4500):
        w.write("grpo", "mathematics", rec(i))
    sink = w._sinks[("grpo", "mathematics")]
    assert len(sink._buf) == 500            # only the current row group is buffered
    w.close()
    pf = pq.ParquetFile(tmp_path / "grpo" / "mathematics" / "part-00000.parquet")
    assert pf.metadata.num_rows == 4500 and pf.metadata.num_row_groups == 3
    assert json.loads(pf.read().to_pylist()[7]["provenance"]) == {"i": 7}


def test_rejection_samples_flushed_without_close(tmp_path):
    w = OutputWriter(tmp_path, "jsonl", False, 100)
    w.append_jsonl("rejections/s.jsonl", {"reason": "x"})
    w.append_jsonl("quarantine/s/r.jsonl", {"raw": 1})
    # no close(): simulates a crash
    assert (tmp_path / "rejections" / "s.jsonl").read_text(encoding="utf-8").strip() == '{"reason": "x"}'
    assert (tmp_path / "quarantine" / "s" / "r.jsonl").read_text(encoding="utf-8").strip() == '{"raw": 1}'
    w.close()


def test_resume_appends_new_shards_and_samples(tmp_path):
    w = OutputWriter(tmp_path, "jsonl", False, 100)
    w.write("grpo", "mathematics", rec(0))
    w.append_jsonl("rejections/s.jsonl", {"n": 0})
    w.close()
    w2 = OutputWriter(tmp_path, "jsonl", False, 100, resume=True)
    w2.write("grpo", "mathematics", rec(1))
    w2.append_jsonl("rejections/s.jsonl", {"n": 1})
    w2.close()
    d = tmp_path / "grpo" / "mathematics"
    assert sorted(p.name for p in d.iterdir()) == ["part-00000.jsonl", "part-00001.jsonl"]
    assert len((tmp_path / "rejections" / "s.jsonl").read_text(encoding="utf-8").splitlines()) == 2
