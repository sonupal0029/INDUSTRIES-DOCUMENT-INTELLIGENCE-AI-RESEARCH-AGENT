"""API-key authentication and rate limiting (framework-free, so they can be unit-tested).

Each API key is bound to exactly ONE workspace. The workspace is derived from the key on the server,
never taken from the request body or URL - so a user cannot read another workspace by changing an id.
This is simple on purpose. JWT/OAuth with real users arrives with the database in Phase 12.
"""
from __future__ import annotations

import hmac
import re
import threading
import time
from collections import defaultdict, deque
from typing import Callable

from app.core.errors import AuthenticationError, RateLimitExceeded

_WORKSPACE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MIN_KEY_LENGTH = 16


def parse_api_keys(raw: str) -> dict[str, str]:
    """'key1:workspaceA,key2:workspaceB' -> {'key1': 'workspaceA', ...}. Raises ValueError on bad input."""
    keys: dict[str, str] = {}
    for item in (p.strip() for p in raw.split(",")):
        if not item:
            continue
        key, sep, workspace = item.partition(":")
        if not sep or not _WORKSPACE.match(workspace):
            raise ValueError("API_KEYS entries must look like key:workspace (workspace: letters, digits, _ or -).")
        if len(key) < MIN_KEY_LENGTH:
            raise ValueError(f"API keys must be at least {MIN_KEY_LENGTH} characters long.")
        keys[key] = workspace
    return keys


class Authenticator:
    def __init__(self, keys: dict[str, str], allow_anonymous: bool = False):
        self.keys, self.allow_anonymous = keys, allow_anonymous

    def workspace_for(self, api_key: str | None) -> str:
        if not self.keys:
            if self.allow_anonymous:
                return "dev"
            raise AuthenticationError("The server has no API keys configured (set API_KEYS in .env).")
        if not api_key:
            raise AuthenticationError("Missing API key. Send it in the X-API-Key header.")
        match = None
        for known, workspace in self.keys.items():      # no early exit: comparison time does not reveal which key matched
            if hmac.compare_digest(known.encode(), api_key.encode()):
                match = workspace
        if match is None:
            raise AuthenticationError("Invalid API key.")
        return match


class RateLimiter:
    """Sliding-window limiter, in memory (one process). A multi-server deployment needs Redis (later phase)."""

    def __init__(self, limit: int, window_s: int = 60, clock: Callable[[], float] = time.monotonic):
        self.limit, self.window_s, self.clock = limit, window_s, clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        if self.limit <= 0:
            return                                      # 0 disables limiting
        with self._lock:
            self._check_locked(key)

    def _check_locked(self, key: str) -> None:
        now, hits = self.clock(), self._hits[key]
        while hits and hits[0] <= now - self.window_s:
            hits.popleft()
        if len(hits) >= self.limit:
            raise RateLimitExceeded("Too many requests. Please slow down.", retry_after_s=max(1, int(hits[0] + self.window_s - now) + 1))
        hits.append(now)
        if len(self._hits) > 10_000:                    # bound memory: drop idle keys
            for k in [k for k, v in self._hits.items() if not v or v[-1] <= now - self.window_s]:
                del self._hits[k]
