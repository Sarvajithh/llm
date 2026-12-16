"""One scoring entry point for every stage (RFT filtering, DPO pairs, GRPO rewards, evaluation).

score in [0, 1]: math = 0/1 (math-verify); code = fraction of tests passed. `correct` means score == 1.
"""
from __future__ import annotations

from typing import Any

from .math import math_score
from .sandbox import Sandbox, SandboxConfig, extract_code

CODE_TYPES = {"unit_tests"}


class Scorer:
    def __init__(self, sandbox_cfg: dict[str, Any] | None = None, use_math_verify: bool | None = None):
        self._sandbox_cfg = SandboxConfig.from_dict(sandbox_cfg)
        self._sandbox: Sandbox | None = None
        self.use_math_verify = use_math_verify

    @property
    def sandbox(self) -> Sandbox:
        if self._sandbox is None:
            self._sandbox = Sandbox(self._sandbox_cfg)
        return self._sandbox

    def score_batch(self, completions: list[str], verifiers: list[dict[str, Any]],
                    thinking: list[bool]) -> list[float]:
        scores: list[float | None] = [None] * len(completions)
        code_jobs, code_idx = [], []
        for i, (c, v, th) in enumerate(zip(completions, verifiers, thinking)):
            vt = v.get("type")
            if vt == "math_answer":
                scores[i] = math_score(c, v, th, self.use_math_verify)
            elif vt in CODE_TYPES:
                named = v.get("named") or {}
                code_jobs.append({"code": extract_code(c), "tests": v.get("tests"), "tests_format": v.get("tests_format"),
                                  "num_tests": v.get("num_tests"), "fn_name": named.get("fn_name")})
                code_idx.append(i)
            else:
                raise ValueError(f"no scorer for verifier type {vt!r}")
        if code_jobs:
            for i, r in zip(code_idx, self.sandbox.score_many(code_jobs)):
                scores[i] = r.score
        return [float(s) for s in scores]  # type: ignore[arg-type]
