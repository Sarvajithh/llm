"""Network failures: retries, reopen-and-skip streaming, files_failed, exit codes, --resume."""
import glob
import json

import pytest

from nemotron_prep import cli, hf_io, netretry
from nemotron_prep import pipeline as pl
from nemotron_prep.config import load_config_dict
from nemotron_prep.hf_io import SourceMeta
from nemotron_prep.validate import validate_output_dir

from conftest import read_jsonl


class HTTP503(Exception):
    def __init__(self):
        super().__init__("503 Service Unavailable")
        self.response = type("R", (), {"status_code": 503})()


class HTTP404(Exception):
    def __init__(self):
        super().__init__("404")
        self.response = type("R", (), {"status_code": 404})()


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    slept = []
    monkeypatch.setattr(netretry, "SLEEP", slept.append)
    return slept


# ------------------------------------------------------------------ retry policy
def test_with_retry_recovers_from_transient_errors(no_sleep):
    errs = [HTTP503(), TimeoutError("timed out"), ConnectionResetError(104, "Connection reset by peer")]

    def fn():
        if errs:
            raise errs.pop(0)
        return "ok"

    assert netretry.with_retry(fn) == "ok"
    assert len(no_sleep) == 3


def test_with_retry_gives_up_after_6_attempts_within_2_minutes(no_sleep):
    calls = []

    def fn():
        calls.append(1)
        raise HTTP503()

    with pytest.raises(HTTP503):
        netretry.with_retry(fn)
    assert len(calls) == 6 and len(no_sleep) == 5 and sum(no_sleep) <= 120


def test_with_retry_does_not_retry_client_errors(no_sleep):
    calls = []

    def fn():
        calls.append(1)
        raise HTTP404()

    with pytest.raises(HTTP404):
        netretry.with_retry(fn)
    assert len(calls) == 1


def test_transient_classification_walks_exception_chain():
    try:
        try:
            raise ConnectionResetError(104, "reset")
        except Exception as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as e:
        assert netretry.is_transient(e)
    assert not netretry.is_transient(ValueError("CastError: column mismatch"))


# ------------------------------------------------------------------ streaming reopen
class FlakyStream:
    """Fake IterableDataset: the first `breaks` opens die after `die_after` rows with a connection reset."""

    def __init__(self, rows, state, die_after=3):
        self.rows, self.state, self.die_after, self._skip = rows, state, die_after, 0

    def skip(self, n):
        s = FlakyStream(self.rows, self.state, self.die_after)
        s._skip = n
        return s

    def __iter__(self):
        for j, r in enumerate(self.rows[self._skip:]):
            if self.state["breaks"] > 0 and j == self.die_after:
                self.state["breaks"] -= 1
                raise ConnectionResetError(104, "Connection reset by peer")
            yield r


def test_resilient_stream_reopens_and_skips_rows_already_yielded():
    rows = [{"i": i} for i in range(10)]
    state = {"breaks": 2, "opens": 0}

    def opener():
        state["opens"] += 1
        return FlakyStream(rows, state)

    got = list(hf_io.resilient_stream(opener, "x"))
    assert [r["i"] for _, r in got] == list(range(10))          # no row lost, none duplicated
    assert [i for i, _ in got] == list(range(10)) and state["opens"] == 3


def test_resilient_stream_raises_non_transient_errors():
    def opener():
        raise ValueError("CastError")

    with pytest.raises(ValueError):
        list(hf_io.resilient_stream(opener, "x"))


# ------------------------------------------------------------------ per_file download path
def per_file_setup(tmp_path, monkeypatch, fail_times):
    for name, n in (("a.jsonl", 3), ("b.jsonl", 2)):
        (tmp_path / name).write_text("".join(json.dumps({"k": f"{name}-{i}"}) + "\n" for i in range(n)), encoding="utf-8")
    calls = []

    def fake_download(repo, filename, repo_type=None, revision=None, token=None):
        calls.append((filename, revision, repo_type))
        if fail_times.get(filename, 0) > 0:
            fail_times[filename] -= 1
            raise HTTP503()
        return str(tmp_path / filename)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    cfg = load_config_dict({"sources": [{"name": "s", "hf_id": "x/s", "role": "sft", "load_mode": "per_file"}]})
    meta = SourceMeta("x/s", "sha1", "mit", "dataset_card", files=["a.jsonl", "b.jsonl", "README.md"])
    return cfg, meta, calls


def test_per_file_downloads_with_retry_then_reads_local_copy(tmp_path, monkeypatch):
    cfg, meta, calls = per_file_setup(tmp_path, monkeypatch, {"a.jsonl": 2})
    errors = []
    rows = list(hf_io.iter_rows(cfg["sources"][0], cfg["run"], meta, None, None, lambda w, e: errors.append(w)))
    assert [r["k"] for r, _ in rows] == ["a.jsonl-0", "a.jsonl-1", "a.jsonl-2", "b.jsonl-0", "b.jsonl-1"]
    assert errors == []
    assert calls[0] == ("a.jsonl", "sha1", "dataset") and len(calls) == 4   # 2 failures + 2 successes
    assert rows[3][1]["unit"] == "b.jsonl" and rows[3][1]["index"] == 0


def test_per_file_failed_file_is_reported_and_others_continue(tmp_path, monkeypatch):
    cfg, meta, _ = per_file_setup(tmp_path, monkeypatch, {"a.jsonl": 99})
    errors = []
    rows = list(hf_io.iter_rows(cfg["sources"][0], cfg["run"], meta, None, None, lambda w, e: errors.append(w)))
    assert errors == ["a.jsonl"] and [r["k"] for r, _ in rows] == ["b.jsonl-0", "b.jsonl-1"]


def test_per_file_units_resume_skips_rows(tmp_path, monkeypatch):
    cfg, meta, _ = per_file_setup(tmp_path, monkeypatch, {})
    rows = list(hf_io.iter_rows(cfg["sources"][0], cfg["run"], meta, None, None, lambda w, e: None, units={"a.jsonl": 2}))
    assert [(r["k"], c["index"]) for r, c in rows] == [("a.jsonl-2", 2)]


# ------------------------------------------------------------------ pipeline: files_failed, exit codes, resume
MATH_RL = {"name": "m", "hf_id": "x/m", "role": "rl", "verifier_type": "math_answer", "domain_hint": "mathematics"}
MATH_RL2 = {**MATH_RL, "name": "m2", "hf_id": "x/m2"}


def math_rows(prefix, n):
    return [{"question": f"{prefix}: compute {i} plus {i}, give a number.", "expected_answer": str(2 * i)} for i in range(n)]


def install_fake_hf(monkeypatch, rows_by_source, fail):
    """fail: {source: (unit, after_n_rows)}; failure happens only while fail[source] is set."""
    monkeypatch.setattr(pl, "resolve_source_meta",
                        lambda src, token, log=None: SourceMeta(src["hf_id"], src.get("revision") or "rev0", "mit", "card"))
    seen_units = []

    def fake_iter(src, run_cfg, meta, token, limit, on_error, units=None):
        seen_units.append((src["name"], units))
        unit = "None/train"
        skip = (units or {}).get(unit, 0)
        try:
            for i, row in enumerate(rows_by_source[src["name"]]):
                if i < skip:
                    continue
                f = fail.get(src["name"])
                if f and i == f[1]:
                    raise ConnectionResetError(104, "reset after retries")
                yield row, {"config": None, "split": "train", "file": None, "index": i, "unit": unit}
        except Exception as e:
            on_error(unit, e)

    monkeypatch.setattr(pl, "iter_rows", fake_iter)
    return seen_units


def write_cfg(tmp_path, out):
    import yaml
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump({"run": {"output_dir": str(out), "progress_every": 0},
                                 "sources": [MATH_RL, MATH_RL2]}), encoding="utf-8")
    return str(p)


def test_failed_unit_recorded_exit_code_and_validate(tmp_path, monkeypatch):
    out = tmp_path / "out"
    install_fake_hf(monkeypatch, {"m": math_rows("m", 5), "m2": math_rows("m2", 3)}, {"m": ("None/train", 2)})
    cfgp = write_cfg(tmp_path, out)
    assert cli.main(["run", "-c", cfgp]) == 2
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["files_failed"] == [{"source": "m", "file": "None/train", "error": "ConnectionResetError: [Errno 104] reset after retries", "rows_read": 2}]
    assert rep["rows_read"] == {"m|None/train": 2, "m2|None/train": 3}
    man = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert man["files_failed"] == rep["files_failed"] and man["phase"] == "finished"
    res = validate_output_dir(str(out))
    assert not res["ok"] and res["load_problems"]
    assert cli.main(["run", "-c", cfgp, "--allow-partial"]) == 0


def test_resume_reprocesses_only_failed_unit_and_keeps_other_outputs(tmp_path, monkeypatch):
    out = tmp_path / "out"
    rows = {"m": math_rows("m", 5), "m2": math_rows("m2", 3)}
    fail = {"m": ("None/train", 2)}
    seen = install_fake_hf(monkeypatch, rows, fail)
    cfgp = write_cfg(tmp_path, out)
    assert cli.main(["run", "-c", cfgp]) == 2
    m2_before = (out / "grpo" / "mathematics" / "part-00000.jsonl").read_text(encoding="utf-8")

    fail.clear()                      # the network is back
    seen.clear()
    assert cli.main(["run", "-c", cfgp, "--resume"]) == 0
    assert seen == [("m", {"None/train": 2})]               # only the failed unit, skipping rows read
    assert (out / "grpo" / "mathematics" / "part-00000.jsonl").read_text(encoding="utf-8") == m2_before
    recs = [r for p in sorted(glob.glob(str(out / "grpo" / "mathematics" / "part-*.jsonl"))) for r in read_jsonl(p)]
    prompts = sorted(r["prompt"] for r in recs)
    assert len(prompts) == 8 and len(set(prompts)) == 8      # 5 + 3, nothing lost or duplicated
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["files_failed"] == [] and rep["sources"]["m"]["accepted"] == {"grpo": 5}
    assert rep["sources"]["m2"]["accepted"] == {"grpo": 3} and rep["sources"]["m"]["load_errors"] == []
    assert validate_output_dir(str(out))["ok"]


def test_resume_without_failures_is_a_noop(tmp_path, monkeypatch):
    out = tmp_path / "out"
    seen = install_fake_hf(monkeypatch, {"m": math_rows("m", 2), "m2": math_rows("m2", 2)}, {})
    cfgp = write_cfg(tmp_path, out)
    assert cli.main(["run", "-c", cfgp]) == 0
    seen.clear()
    assert cli.main(["run", "-c", cfgp, "--resume", "--only", "m"]) == 0
    assert seen == []


def test_report_written_after_each_source(tmp_path, monkeypatch):
    out = tmp_path / "out"
    install_fake_hf(monkeypatch, {"m": math_rows("m", 2), "m2": math_rows("m2", 2)}, {})
    phases = []
    real = pl.Pipeline._manifest

    def spy(self, phase, **kw):
        phases.append((phase, (out / "report.json").exists()))
        return real(self, phase, **kw)

    monkeypatch.setattr(pl.Pipeline, "_manifest", spy)
    cli.main(["run", "-c", write_cfg(tmp_path, out)])
    assert [p for p, _ in phases] == ["started", "source_done:m", "source_done:m2", "finished"]
    assert phases[1][1] is True
