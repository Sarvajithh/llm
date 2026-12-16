"""Test harness that runs INSIDE the sandbox (copied into the container; standard library only).

Usage: python harness.py /work   (reads /work/job.json and /work/solution.py, prints one JSON line)
job = {"format": ..., "tests": ..., "timeout": seconds per test, "fn_name": optional}
result = {"passed": int, "total": int, "error": str|null}
"""
import json
import os
import re
import subprocess
import sys


def _tokens(s):
    return s.replace("\r\n", "\n").split()


def _same_output(got, want):
    a, b = _tokens(got), _tokens(want)
    if a == b:
        return True
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            if abs(float(x) - float(y)) > 1e-6 * max(1.0, abs(float(y))):
                return False
        except ValueError:
            return False
    return True


def _run(cmd, cwd, stdin, timeout):
    return subprocess.run(cmd, cwd=cwd, input=stdin, capture_output=True, text=True, timeout=timeout)


def stdio(work, tests, timeout):
    passed = 0
    for t in tests:
        inp = t.get("input", t.get("stdin", ""))
        out = t.get("output", t.get("expected_output", t.get("stdout", "")))
        inp = "\n".join(inp) if isinstance(inp, list) else str(inp)
        out = "\n".join(out) if isinstance(out, list) else str(out)
        try:
            r = _run([sys.executable, "solution.py"], work, inp, timeout)
            passed += int(r.returncode == 0 and _same_output(r.stdout, out))
        except subprocess.TimeoutExpired:
            pass
    return passed, len(tests)


_CALL = r'''
import json, sys
sys.setrecursionlimit(100000)
sys.path.insert(0, ".")
import solution
case = json.load(open("case.json"))
fn = getattr(solution, case["fn_name"], None)
if fn is None and hasattr(solution, "Solution"):
    fn = getattr(solution.Solution(), case["fn_name"])
args = case["input"]
res = fn(*args) if isinstance(args, list) else fn(args)
want = case["output"]
ok = res == want or (isinstance(want, list) and len(want) == 1 and res == want[0])
if not ok and isinstance(res, tuple):
    ok = list(res) == want
print("OK" if ok else "FAIL")
'''


def function_calls(work, tests, timeout, fn_name=None):
    passed = 0
    with open(os.path.join(work, "_call.py"), "w") as fh:
        fh.write(_CALL)
    for t in tests:
        name = t.get("fn_name") or fn_name
        with open(os.path.join(work, "case.json"), "w") as fh:
            json.dump({"fn_name": name, "input": t.get("input"), "output": t.get("output")}, fh)
        try:
            r = _run([sys.executable, "_call.py"], work, "", timeout)
            passed += int(r.stdout.strip().endswith("OK"))
        except subprocess.TimeoutExpired:
            pass
    return passed, len(tests)


def asserts(work, tests, timeout):
    passed = 0
    for i, t in enumerate(tests):
        path = os.path.join(work, f"_assert_{i}.py")
        with open(path, "w") as fh:
            fh.write("from solution import *\n" + t + "\n")
        try:
            passed += int(_run([sys.executable, path], work, "", timeout).returncode == 0)
        except subprocess.TimeoutExpired:
            pass
    return passed, len(tests)


def pytest_module(work, module, timeout, n_tests):
    with open(os.path.join(work, "test_solution.py"), "w") as fh:
        fh.write(module)
    total = n_tests or len(re.findall(r"^\s*def test_\w*\s*\(", module, re.M)) or 1
    try:
        r = _run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_solution.py"],
                 work, "", timeout * max(1, total))
    except subprocess.TimeoutExpired:
        return 0, total
    m = re.search(r"(\d+) passed", r.stdout)
    return min(int(m.group(1)) if m else 0, total), total


def main(work):
    job = json.load(open(os.path.join(work, "job.json")))
    fmt, tests, timeout = job["format"], job["tests"], float(job.get("timeout", 4))
    if fmt in ("stdio_cases", "function_call_cases", "assert_list", "string_list") and isinstance(tests, str):
        tests = json.loads(tests)
    if fmt == "stdio_cases":
        p, t = stdio(work, tests, timeout)
    elif fmt == "function_call_cases":
        p, t = function_calls(work, tests, timeout, job.get("fn_name"))
    elif fmt == "assert_list":
        p, t = asserts(work, tests, timeout)
    elif fmt == "pytest_module":
        p, t = pytest_module(work, tests, timeout, job.get("num_tests"))
    elif fmt == "stdio_io_lists":       # {"inputs": [...], "outputs": [...], "fn_name"?}, maybe under input_output
        if isinstance(tests, str):
            tests = json.loads(tests)
        probe = tests.get("input_output", tests)
        if isinstance(probe, str):
            probe = json.loads(probe)
        cases = [{"input": i, "output": o} for i, o in zip(probe.get("inputs", []), probe.get("outputs", []))]
        if probe.get("fn_name"):
            p, t = function_calls(work, cases, timeout, probe["fn_name"])
        else:
            p, t = stdio(work, cases, timeout)
    else:
        print(json.dumps({"passed": 0, "total": 0, "error": f"unsupported test format {fmt}"}))
        return
    print(json.dumps({"passed": p, "total": t, "error": None}))


if __name__ == "__main__":
    main(sys.argv[1])
