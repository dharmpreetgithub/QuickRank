"""Two-tier cache for retrieval candidates: in-process LRU (L1) in front of Redis (L2).

What is cached, and why that is safe under live inventory:
  Retrieval output depends only on the normalised query and the index version,
  not on the user or the dark store. Availability and personalisation are
  applied after the cache, on every request. So a stock change never needs a
  cache invalidation, and one cached entry serves every store in a city.

Redis failures trip a circuit breaker; while open, the service runs on L1 only
instead of paying a timeout on every request.
"""
from __future__ import annotations

import struct
import time
from collections import OrderedDict

import numpy as np

from quickrank.retrieval.hybrid import Candidates
from quickrank.serving.resp import AsyncRedis, RedisError

_MAGIC = b"QRC1"


def encode_candidates(c: Candidates) -> bytes:
    n, d = len(c.ids), len(c.qvec)
    return b"".join([_MAGIC, struct.pack("<II", n, d), c.ids.astype("<i8").tobytes(), c.rrf.astype("<f8").tobytes(),
                     c.bm25.astype("<f8").tobytes(), c.bm25_rank.astype("<i8").tobytes(),
                     c.dense.astype("<f8").tobytes(), c.dense_rank.astype("<i8").tobytes(),
                     c.qvec.astype("<f4").tobytes()])


def decode_candidates(b: bytes) -> Candidates:
    if b[:4] != _MAGIC:
        raise ValueError("bad cache payload")
    n, d = struct.unpack("<II", b[4:12])
    o = 12

    def take(dtype, count):
        nonlocal o
        size = np.dtype(dtype).itemsize * count
        a = np.frombuffer(b, dtype=dtype, count=count, offset=o).copy()
        o += size
        return a
    ids = take("<i8", n); rrf = take("<f8", n); bm = take("<f8", n); bmr = take("<i8", n)
    de = take("<f8", n); der = take("<i8", n); qv = take("<f4", d)
    return Candidates(ids, rrf, bm, bmr, de, der, qv)


class LocalTTLCache:
    def __init__(self, max_items: int = 20_000, ttl_s: float = 300.0):
        self.max_items, self.ttl = max_items, ttl_s
        self._d: OrderedDict[str, tuple[float, object]] = OrderedDict()

    def get(self, key: str):
        item = self._d.get(key)
        if item is None:
            return None
        exp, val = item
        if exp < time.monotonic():
            self._d.pop(key, None)
            return None
        self._d.move_to_end(key)
        return val

    def set(self, key: str, val) -> None:
        self._d[key] = (time.monotonic() + self.ttl, val)
        self._d.move_to_end(key)
        while len(self._d) > self.max_items:
            self._d.popitem(last=False)

    def __len__(self):
        return len(self._d)


class CircuitBreaker:
    """closed -> open after `threshold` consecutive failures; half-open after `cooldown_s`."""

    def __init__(self, threshold: int = 5, cooldown_s: float = 10.0):
        self.threshold, self.cooldown = threshold, cooldown_s
        self.failures = 0
        self.opened_at: float | None = None

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if time.monotonic() - self.opened_at >= self.cooldown else "open"

    def allow(self) -> bool:
        return self.state != "open"

    def success(self):
        self.failures = 0
        self.opened_at = None

    def failure(self):
        self.failures += 1
        if self.failures >= self.threshold or self.state == "half_open":
            self.opened_at = time.monotonic()


class CandidateCache:
    def __init__(self, index_version: str, redis: AsyncRedis | None = None, ttl_s: int = 300,
                 l1_items: int = 20_000, metrics=None):
        self.prefix = f"qr:cand:{index_version}:"
        self.l1 = LocalTTLCache(l1_items, ttl_s)
        self.redis = redis
        self.ttl = ttl_s
        self.breaker = CircuitBreaker()
        self.metrics = metrics

    def _count(self, name, **labels):
        if self.metrics:
            self.metrics.inc(name, **labels)

    async def get(self, key: str) -> Candidates | None:
        v = self.l1.get(key)
        if v is not None:
            self._count("cache_requests_total", layer="l1", result="hit")
            return v
        self._count("cache_requests_total", layer="l1", result="miss")
        if self.redis is None or not self.breaker.allow():
            return None
        try:
            raw = await self.redis.get(self.prefix + key)
            self.breaker.success()
        except RedisError:
            self.breaker.failure()
            self._count("cache_errors_total", layer="l2")
            return None
        if raw is None:
            self._count("cache_requests_total", layer="l2", result="miss")
            return None
        self._count("cache_requests_total", layer="l2", result="hit")
        c = decode_candidates(raw)
        self.l1.set(key, c)
        return c

    async def set(self, key: str, c: Candidates) -> None:
        self.l1.set(key, c)
        if self.redis is None or not self.breaker.allow():
            return
        try:
            await self.redis.set(self.prefix + key, encode_candidates(c), ex=self.ttl)
            self.breaker.success()
        except RedisError:
            self.breaker.failure()
            self._count("cache_errors_total", layer="l2")
