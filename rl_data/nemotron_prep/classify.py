"""Domain / subdomain classification.

Fixed-domain sources trust their `domain_hint` (the dataset IS the domain); the only content
override is a strong CUDA signal. Mixed sources (domain_hint: auto, e.g. GenRM) use keyword scoring
and drop records that score below threshold. Everything is heuristic and recorded in provenance
(`classification.method`, `classification.scores`) so it can be audited or replaced.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

CUDA_PATTERNS = [r"__global__", r"<<<", r"\bthreadIdx\b", r"\bblockIdx\b", r"\bcudaMalloc\w*", r"__shared__",
                 r"\bnvcc\b", r"\bcuda[A-Z]\w+", r"cooperative_groups", r"__syncthreads", r"\bcublas\w*",
                 r"\bcudnn\b", r"__shfl\w*", r"\bCUDA\b", r"\bkernel\b"]
CP_PATTERNS = [r"(?im)^\s*[#*]*\s*input( format)?[*]*\s*:?\s*$", r"(?im)^\s*[#*]*\s*output( format)?[*]*\s*:?\s*$",
               r"(?i)\btime limit\b", r"(?i)\bmemory limit\b", r"(?i)\bstandard input\b|\bstdin\b",
               r"(?i)\bsample (input|test)s?\b|\bexamples?\s*\n+\s*input", r"(?i)\bconstraints?\b",
               r"(?i)\bcodeforces\b|\batcoder\b|\bleetcode\b|\bicpc\b|\bcodechef\b",
               r"\b1\s*(\\le|≤|<=)\s*[a-z]\w*\s*(\\le|≤|<=)\s*\d", r"(?i)\btest cases?\b"]
MATH_PATTERNS = [r"\\frac", r"\\sum", r"\\int", r"\\sqrt", r"\\boxed", r"\$[^$\n]{2,}\$", r"\\mathbb",
                 r"(?i)\b(prove|show that|find all|compute|evaluate|simplify|solve for|determine)\b",
                 r"(?i)\b(integers?|primes?|polynomials?|triangles?|probability|real numbers?|matrix|derivative|limit)\b"]
CODING_PATTERNS = [r"```", r"\bdef \w+\(", r"#include\s*<", r"\bclass \w+", r"\bfunction\b", r"\bimport \w+",
                   r"(?i)\bAPI\b", r"(?i)\bcompil\w+", r"(?i)\bbug\b", r"(?i)\bexception\b", r"(?i)\brefactor",
                   r"(?i)\bunit tests?\b", r"(?i)\brepository\b|\brepo\b", r"\bSQL\b", r"(?i)\bdocker",
                   r"(?i)\bpython\b|\bjava(script)?\b|\brust\b|\btypescript\b|\bgolang\b|\bc\+\+\b"]

THRESHOLDS = {"cuda_programming": 3, "competitive_programming": 3, "general_coding": 3, "mathematics": 3}
PRIORITY = ["cuda_programming", "competitive_programming", "general_coding", "mathematics"]
CUDA_OVERRIDE_MIN = 5

MATH_SUB = [
    ("geometry", r"\b(triangle|circle|angle|polygon|tangent|chord|inscribed|circumscribed|parallelogram|quadrilateral|perpendicular)\b"),
    ("number_theory", r"\b(prime|divisib\w*|gcd|lcm|modulo|congruen\w*|remainder|diophantine|digits?)\b"),
    ("combinatorics", r"\b(permutations?|combinations?|arrange\w*|subsets?|binomial|pigeonhole|coloring|ways)\b"),
    ("probability_statistics", r"\b(probability|expected value|random|variance|distribution)\b"),
    ("calculus_analysis", r"(\\int|\\lim|\bderivative|\bintegral|\bconverge\w*|\bcontinuous)"),
    ("linear_algebra", r"\b(matrix|matrices|determinant|eigen\w*|vector space|linear map)\b"),
    ("inequalities", r"\binequalit\w+|\bmaximum value\b|\bminimum value\b"),
    ("functional_equations", r"functional equation|f\(x\s*\+\s*y\)"),
    ("algebra", r"\b(polynomial|equation|roots?|quadratic|sequence|solve for|system of)\b"),
]
CP_SUB = [
    ("graph", r"\b(graph|tree|vertex|vertices|edges?|shortest path|dfs|bfs|dijkstra|nodes?)\b"),
    ("dynamic_programming", r"\b(dp|dynamic programming|knapsack|subsequence|memoiz\w+)\b"),
    ("string", r"\b(string|substring|palindrome|prefix|suffix|lexicographic\w*)\b"),
    ("math_number_theory", r"\b(prime|modulo|mod|gcd|divisors?)\b|998244353|10\^9\s*\+\s*7"),
    ("data_structures", r"\b(segment tree|fenwick|priority queue|heap|stack|queue|disjoint set|dsu|range quer\w+)\b"),
    ("combinatorics", r"\b(permutations?|combinatori\w+|binomial|number of ways)\b"),
    ("geometry", r"\b(polygon|convex|coordinates|euclidean|rectangle|circle)\b"),
    ("greedy_sorting", r"\b(greedy|sorted?|minimum number|maximum number)\b"),
    ("interactive", r"\binteractive\b|\bflush\b"),
]
CUDA_SUB = [
    ("performance_optimization", r"(?i)(coalesc\w+|occupancy|shared memory|tiling|bank conflict|warp divergence|optimi[sz]\w+|speed ?up|register pressure|vectori[sz]ed)"),
    ("library_usage", r"(?i)(cublas|cudnn|thrust|cub::|cufft|cusparse|nccl)"),
    ("host_api_memory_streams", r"(cudaMalloc|cudaMemcpy|cudaStream|cudaEvent|(?i:unified memory|pinned memory))"),
    ("debugging_correctness", r"(?i)\b(bug|race condition|illegal memory|compute-sanitizer|cuda-memcheck|fix)\b"),
    ("porting_conversion", r"(?i)\b(convert|port|translate|pytorch|numpy|cpu (code|implementation))\b"),
    ("kernel_authoring", r"__global__|(?i:\bkernel\b)"),
]
LANGS = [
    ("python", r"```python|\bdef \w+\(|^\s*import \w+|\bpython\b"),
    ("cpp", r"```(?:cpp|c\+\+)|#include\s*<|\bstd::|\bC\+\+\b"),
    ("java", r"```java|\bpublic (?:static )?class\b|System\.out"),
    ("javascript", r"```(?:js|javascript|typescript|ts)|\bconst \w+ =|\bnpm\b|\bTypeScript\b"),
    ("rust", r"```rust|\bfn \w+\(|\bcargo\b"),
    ("go", r"```go|\bfunc \w+\(|\bgolang\b"),
    ("sql", r"(?is)\bSELECT\b.*\bFROM\b"),
    ("shell", r"```(?:bash|sh|shell)|\bchmod\b|#!/bin/"),
]
TASKS = [
    ("bug_fix", r"(?i)\b(bug|fix|error|exception|traceback|crash|not working|fails?)\b"),
    ("test_writing", r"(?i)\b(unit tests?|pytest|test cases?|jest|junit)\b"),
    ("refactor_review", r"(?i)\b(refactor|review|optimi[sz]e|clean up|improve)\b"),
    ("explanation", r"(?i)\b(explain|what does|why does|how does|walk me through)\b"),
    ("implementation", r"(?i)\b(write|implement|create|build|generate|develop)\b"),
]


@dataclass
class Classification:
    domain: Optional[str]
    subdomain: str = "general"
    method: str = ""
    scores: Dict[str, int] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)


def _score(patterns: List[str], prompt: str, resp: str) -> int:
    s = 0
    for p in patterns:
        if re.search(p, prompt):
            s += 2
        if resp and re.search(p, resp[:4000]):
            s += 1
    return s


def _best(table: List[Tuple[str, str]], text: str, default: str) -> str:
    best, best_n = default, 0
    for name, pat in table:
        n = len(re.findall(pat, text, re.I))
        if n > best_n:
            best, best_n = name, n
    return best


def _subdomain(domain: str, prompt: str, resp: str, meta: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    extra: Dict[str, Any] = {}
    if domain == "mathematics":
        return _best(MATH_SUB, prompt, "general"), extra
    if domain == "competitive_programming":
        tags = meta.get("tags") or meta.get("category") or ""
        tag_text = " ".join(map(str, tags)) if isinstance(tags, list) else str(tags)
        return _best(CP_SUB, f"{tag_text}\n{prompt}", "implementation"), extra
    if domain == "cuda_programming":
        return _best(CUDA_SUB, f"{prompt}\n{resp[:3000]}", "general"), extra
    blob = f"{prompt}\n{resp[:3000]}"
    lang = "unknown"
    best_n = 0
    for name, pat in LANGS:
        n = len(re.findall(pat, blob, re.M))
        if n > best_n:
            lang, best_n = name, n
    extra["language"] = lang
    task = next((t for t, p in TASKS if re.search(p, prompt)), "other")
    return task, extra


def classify(prompt: str, response: str, src: Dict[str, Any], meta: Dict[str, Any]) -> Classification:
    scores = {"cuda_programming": _score(CUDA_PATTERNS, prompt, response),
              "competitive_programming": _score(CP_PATTERNS, prompt, response),
              "general_coding": _score(CODING_PATTERNS, prompt, response),
              "mathematics": _score(MATH_PATTERNS, prompt, response)}
    hint = src.get("domain_hint", "auto")
    if hint != "auto":
        domain, method = hint, "source_hint"
        if hint != "cuda_programming" and src.get("allow_cuda_override") and scores["cuda_programming"] >= CUDA_OVERRIDE_MIN:
            domain, method = "cuda_programming", "cuda_override"
    else:
        eligible = [d for d in PRIORITY if scores[d] >= THRESHOLDS[d]]
        if not eligible:
            return Classification(None, method="below_threshold", scores=scores)
        top = max(scores[d] for d in eligible)
        domain = next(d for d in PRIORITY if d in eligible and scores[d] == top)
        method = "keyword_scoring"
    sub, extra = _subdomain(domain, prompt, response, meta)
    return Classification(domain, sub, method, scores, extra)
