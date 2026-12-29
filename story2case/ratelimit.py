"""Per-client sliding-window rate limiter for the public demo.

In-memory and per-process on purpose: the demo runs one small instance, and the goal is
only to stop one visitor from using up the free LLM quota for everyone. A multi-instance
deployment would keep these counters in Redis instead.
"""
from __future__ import annotations

import threading
import time
from collections import deque

from fastapi import HTTPException, Request


class RateLimiter:
    def __init__(self, per_minute: int, window_s: float = 60.0, clock=time.monotonic):
        self.per_minute, self.window_s, self._clock = per_minute, window_s, clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        if self.per_minute <= 0:
            return
        now = self._clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= self.window_s:
                q.popleft()
            if len(q) >= self.per_minute:
                retry = max(1, int(self.window_s - (now - q[0])))
                raise HTTPException(429, f"rate limit: {self.per_minute} requests per minute",
                                    headers={"Retry-After": str(retry)})
            q.append(now)
            if len(self._hits) > 10_000:  # bound memory: drop idle clients
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window_s]:
                    del self._hits[k]


def client_ip(request: Request) -> str:
    # Behind Render's (or any) proxy the real client is the first X-Forwarded-For entry.
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"
