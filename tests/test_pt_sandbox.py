"""Sandbox harness, run through the LOCAL runner (tests only: the code below is our own fixtures)."""
import json

import pytest

from src.rewards import Scorer
from src.rewards.sandbox import Sandbox, SandboxConfig, extract_code

LOCAL = SandboxConfig(runner="local", allow_unsafe_local=True, timeout_per_test=5, max_total_seconds=60, max_workers=2)


def test_local_runner_requires_explicit_opt_in():
    with pytest.raises(RuntimeError):
        Sandbox(SandboxConfig(runner="local"))


def test_extract_code_prefers_last_python_block_after_thinking():
    c = "<think>\n```python\nprint('draft')\n```\n</think>\nFinal:\n```text\nnote\n```\n```python\nprint(1)\n```"
    assert extract_code(c) == "print(1)"
    assert extract_code("<think>never closed ```python\nx=1\n```") is None
    assert extract_code("no code here") is None


def test_stdio_partial_credit():
    sb = Sandbox(LOCAL)
    code = "a, b = map(int, input().split())\nprint(a + b if a < 5 else a * b)"
    tests = [{"input": "1 2\n", "output": "3\n"}, {"input": "2 2", "output": "4"}, {"input": "6 2", "output": "8"}]
    r = sb.run(code, tests, "stdio_cases")
    assert (r.passed, r.total) == (2, 3) and abs(r.score - 2 / 3) < 1e-9


def test_function_call_assert_and_pytest_formats():
    sb = Sandbox(LOCAL)
    code = "def add(a, b):\n    return a + b\n"
    calls = [{"type": "function_call", "fn_name": "add", "input": [1, 2], "output": [3]},
             {"type": "function_call", "fn_name": "add", "input": [2, 2], "output": [5]}]
    assert sb.run(code, calls, "function_call_cases").passed == 1
    assert sb.run(code, ["assert add(1, 1) == 2", "assert add(1, 1) == 3"], "assert_list").passed == 1
    module = "from solution import add\n\ndef test_a():\n    assert add(1, 2) == 3\n\ndef test_b():\n    assert add(0, 0) == 1\n"
    r = sb.run(code, module, "pytest_module", 2)
    assert (r.passed, r.total) == (1, 2)


def test_io_lists_and_timeouts():
    sb = Sandbox(SandboxConfig(**{**LOCAL.__dict__, "timeout_per_test": 1}))
    tests = {"input_output": json.dumps({"inputs": ["3\n", "4\n"], "outputs": ["9\n", "16\n"]})}
    assert sb.run("n=int(input())\nprint(n*n)", tests, "stdio_io_lists").passed == 2
    assert sb.run("while True: pass", [{"input": "", "output": "x"}], "stdio_cases").passed == 0


def test_scorer_mixes_math_and_code():
    s = Scorer({"runner": "local", "allow_unsafe_local": True, "max_workers": 2}, use_math_verify=False)
    out = s.score_batch(
        ["<think>x</think>\\boxed{4}", "<think>x</think>\n```python\nprint(int(input())*2)\n```", "<think>x</think>no code"],
        [{"type": "math_answer", "expected_answer_clean": "4"},
         {"type": "unit_tests", "tests": [{"input": "2", "output": "4"}], "tests_format": "stdio_cases", "num_tests": 1},
         {"type": "unit_tests", "tests": [{"input": "2", "output": "4"}], "tests_format": "stdio_cases", "num_tests": 1}],
        [True, True, True])
    assert out == [1.0, 1.0, 0.0]
