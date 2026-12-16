"""Run model-written code against tests in an isolated container; partial credit = passed / total.

The Docker runner starts one throw-away container per solution: no network, read-only root, capped
memory/CPU/PIDs, non-root user, /work mounted from a fresh temp dir. Build the image once:
    docker build -t llm-sandbox:py311 -f docker/sandbox.Dockerfile docker/
The local runner executes code directly on this machine and exists only for unit tests of the harness;
it refuses to run unless `allow_unsafe_local=True` is passed explicitly.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HARNESS = Path(__file__).with_name("harness.py")
_FENCE = re.compile(r"```[ \t]*([\w+#-]*)[^\n]*\n(.*?)```", re.S)


def extract_code(completion: str, language: str = "python") -> str | None:
    """Last fenced block in the answer (after </think>), preferring blocks tagged with the language."""
    text = completion.rsplit("</think>", 1)[1] if "</think>" in completion else completion
    if "<think>" in text and "</think>" not in completion:
        return None
    blocks = _FENCE.findall(text)
    if not blocks:
        return None
    tagged = [b for tag, b in blocks if tag.lower() in (language, "py", "python3")]
    return (tagged or [b for _, b in blocks])[-1].strip() or None


@dataclass
class TestResult:
    passed: int
    total: int
    error: str | None = None

    @property
    def score(self) -> float:
        return self.passed / self.total if self.total else 0.0


@dataclass
class SandboxConfig:
    runner: str = "docker"                 # docker | local (tests only)
    image: str = "llm-sandbox:py311"
    timeout_per_test: float = 4.0
    max_total_seconds: float = 60.0
    memory: str = "512m"
    cpus: str = "1"
    pids: int = 128
    max_workers: int = 6
    allow_unsafe_local: bool = False
    extra_docker_args: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "SandboxConfig":
        d = dict(d or {})
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class Sandbox:
    def __init__(self, cfg: SandboxConfig):
        self.cfg = cfg
        if cfg.runner == "local" and not cfg.allow_unsafe_local:
            raise RuntimeError("local runner executes untrusted code on this machine; it is for tests only "
                               "(set allow_unsafe_local explicitly) - use runner: docker")
        if cfg.runner == "docker" and not shutil.which("docker"):
            raise RuntimeError("docker not found: install Docker (WSL2 integration) and build docker/sandbox.Dockerfile")

    def _command(self, work: Path) -> list[str]:
        if self.cfg.runner == "local":
            return [sys.executable, str(work / "harness.py"), str(work)]
        return ["docker", "run", "--rm", "--network", "none", "--read-only", "--tmpfs", "/tmp:size=64m",
                "--memory", self.cfg.memory, "--memory-swap", self.cfg.memory, "--cpus", self.cfg.cpus,
                "--pids-limit", str(self.cfg.pids), "--user", "65534:65534", "--security-opt", "no-new-privileges",
                "--cap-drop", "ALL", "-v", f"{work}:/work", "-w", "/work", *self.cfg.extra_docker_args,
                self.cfg.image, "python", "/work/harness.py", "/work"]

    def run(self, code: str, tests: Any, tests_format: str, num_tests: int | None = None,
            fn_name: str | None = None) -> TestResult:
        with tempfile.TemporaryDirectory(prefix="sbx_") as tmp:
            work = Path(tmp)
            work.chmod(0o777)
            (work / "solution.py").write_text(code, encoding="utf-8")
            shutil.copy(HARNESS, work / "harness.py")
            (work / "job.json").write_text(json.dumps({"format": tests_format, "tests": tests, "num_tests": num_tests,
                                                       "timeout": self.cfg.timeout_per_test, "fn_name": fn_name}),
                                           encoding="utf-8")
            for p in work.iterdir():
                p.chmod(0o666)
            try:
                r = subprocess.run(self._command(work), capture_output=True, text=True,
                                   timeout=self.cfg.max_total_seconds)
            except subprocess.TimeoutExpired:
                return TestResult(0, num_tests or 1, "total_timeout")
            lines = [ln for ln in r.stdout.strip().splitlines() if ln.startswith("{")]
            if not lines:
                return TestResult(0, num_tests or 1, f"harness_failed: {r.stderr.strip()[-300:]}")
            out = json.loads(lines[-1])
            return TestResult(int(out["passed"]), int(out["total"]), out.get("error"))

    def score_many(self, jobs: list[dict[str, Any]]) -> list[TestResult]:
        def one(job):
            if not job.get("code"):
                return TestResult(0, job.get("num_tests") or 1, "no_code_block")
            return self.run(job["code"], job["tests"], job["tests_format"], job.get("num_tests"), job.get("fn_name"))
        with ThreadPoolExecutor(max_workers=max(1, self.cfg.max_workers)) as ex:
            return list(ex.map(one, jobs))
