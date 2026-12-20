"""Per-principal token-bucket rate limiting (in-process; swap for a Redis Lua script when scaling out)."""
from __future__ import annotations

import time


class TokenBucket:
    def __init__(self, rate_per_s: float, burst: int, max_keys: int = 100_000):
        self.rate, self.burst, self.max_keys = rate_per_s, burst, max_keys
        self._b: dict[str, tuple[float, float]] = {}

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """Returns (allowed, seconds_until_next_token)."""
        now = time.monotonic() if now is None else now
        tokens, last = self._b.get(key, (float(self.burst), now))
        tokens = min(self.burst, tokens + (now - last) * self.rate)
        if tokens >= 1.0:
            self._b[key] = (tokens - 1.0, now)
            return True, 0.0
        self._b[key] = (tokens, now)
        if len(self._b) > self.max_keys:
            self._b.clear()
        return False, (1.0 - tokens) / self.rate
