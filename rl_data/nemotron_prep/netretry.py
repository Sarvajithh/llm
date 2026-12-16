"""Retry with exponential backoff for transient network failures (HTTP 5xx, timeouts, resets).

Errors are classified by walking the exception chain, without importing requests/httpx, because
huggingface_hub and datasets have switched HTTP clients across versions.
"""
from __future__ import annotations

import errno
import random
import time
from typing import Callable, Optional, TypeVar

T = TypeVar("T")
SLEEP: Callable[[float], None] = time.sleep     # patched in tests

DEFAULT_ATTEMPTS = 6
DEFAULT_BASE_DELAY = 2.0      # 2, 4, 8, 16, 32 s between the 6 attempts -> ~62 s of waiting
DEFAULT_MAX_TOTAL = 120.0     # never wait more than ~2 minutes in total

_TRANSIENT_NAMES = (
    "Timeout", "TimeoutError", "TimeoutException", "ReadTimeout", "ConnectTimeout", "PoolTimeout",
    "ConnectionError", "ConnectError", "ConnectionResetError", "ConnectionAbortedError",
    "RemoteDisconnected", "RemoteProtocolError", "NetworkError", "ReadError", "WriteError",
    "ProtocolError", "IncompleteRead", "ChunkedEncodingError", "ClientPayloadError",
    "ServerDisconnectedError", "ClientConnectionError",
)
_TRANSIENT_ERRNOS = {errno.ECONNRESET, errno.ECONNABORTED, errno.ETIMEDOUT, errno.EPIPE,
                     errno.ECONNREFUSED, errno.ENETUNREACH, errno.EHOSTUNREACH}


def _status_code(e: BaseException) -> Optional[int]:
    resp = getattr(e, "response", None)
    code = getattr(resp, "status_code", None) if resp is not None else None
    if code is None:
        code = getattr(e, "status_code", None) or getattr(e, "status", None)
    return code if isinstance(code, int) else None


def _chain(e: BaseException):
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        yield e
        e = e.__cause__ or e.__context__


def is_transient(e: BaseException) -> bool:
    """True for HTTP 5xx / 429, timeouts and connection resets anywhere in the exception chain.
    4xx (auth, not found) and schema/data errors are NOT transient."""
    for x in _chain(e):
        code = _status_code(x)
        if code is not None:
            if code >= 500 or code == 429:
                return True
            if 400 <= code < 500:
                return False
        names = {c.__name__ for c in type(x).__mro__}
        if names & set(_TRANSIENT_NAMES):
            return True
        if isinstance(x, OSError) and x.errno in _TRANSIENT_ERRNOS:
            return True
        msg = str(x).lower()
        if any(s in msg for s in ("connection reset", "timed out", "read timeout", "502 bad gateway",
                                  "503 service", "504 gateway", "500 internal server error",
                                  "server disconnected", "connection aborted", "incomplete read")):
            return True
    return False


def backoff_delays(attempts: int = DEFAULT_ATTEMPTS, base: float = DEFAULT_BASE_DELAY,
                   max_total: float = DEFAULT_MAX_TOTAL):
    """Delays slept BETWEEN attempts (attempts - 1 values), capped so their sum <= max_total."""
    total = 0.0
    for i in range(attempts - 1):
        d = base * (2 ** i) * (0.8 + 0.4 * random.random())
        d = min(d, max(0.0, max_total - total))
        total += d
        yield d


def with_retry(fn: Callable[[], T], what: str = "", attempts: int = DEFAULT_ATTEMPTS,
               base: float = DEFAULT_BASE_DELAY, max_total: float = DEFAULT_MAX_TOTAL,
               sleep: Optional[Callable[[float], None]] = None,
               log: Optional[Callable[[str], None]] = None) -> T:
    delays = list(backoff_delays(attempts, base, max_total))
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:
            if i == attempts - 1 or not is_transient(e):
                raise
            if log:
                log(f"retry {i + 1}/{attempts - 1} {what}: {type(e).__name__}: {str(e)[:160]} "
                    f"(sleep {delays[i]:.1f}s)")
            (sleep or SLEEP)(delays[i])
    raise AssertionError("unreachable")
