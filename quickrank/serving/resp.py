"""A minimal asyncio Redis client speaking RESP2 (no third-party driver available here).

Supports the handful of commands the cache needs. One connection, serialised
with a lock (pipelining is unnecessary at this request rate), per-call
timeouts, and transparent reconnect on the next call after a failure.
"""
from __future__ import annotations

import asyncio


class RedisError(Exception):
    pass


def _encode(*args) -> bytes:
    out = [b"*%d\r\n" % len(args)]
    for a in args:
        if isinstance(a, str):
            a = a.encode()
        elif isinstance(a, int):
            a = str(a).encode()
        out.append(b"$%d\r\n%s\r\n" % (len(a), a))
    return b"".join(out)


class AsyncRedis:
    def __init__(self, host: str = "127.0.0.1", port: int = 6379, timeout: float = 0.05, db: int = 0):
        self.host, self.port, self.timeout, self.db = host, port, timeout, db
        self._r: asyncio.StreamReader | None = None
        self._w: asyncio.StreamWriter | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_url(cls, url: str, timeout: float = 0.05) -> "AsyncRedis":
        # redis://host:port/db
        rest = url.split("://", 1)[-1]
        hostport, _, db = rest.partition("/")
        host, _, port = hostport.partition(":")
        return cls(host or "127.0.0.1", int(port or 6379), timeout, int(db or 0))

    async def _connect(self):
        self._r, self._w = await asyncio.wait_for(asyncio.open_connection(self.host, self.port), self.timeout * 4)
        if self.db:
            self._w.write(_encode("SELECT", self.db))
            await self._w.drain()
            await self._read()

    async def _read(self):
        line = await self._r.readline()
        if not line:
            raise RedisError("connection closed")
        t, body = line[:1], line[1:-2]
        if t == b"+":
            return body.decode()
        if t == b"-":
            raise RedisError(body.decode())
        if t == b":":
            return int(body)
        if t == b"$":
            n = int(body)
            if n < 0:
                return None
            data = await self._r.readexactly(n + 2)
            return data[:-2]
        if t == b"*":
            n = int(body)
            return None if n < 0 else [await self._read() for _ in range(n)]
        raise RedisError(f"bad reply type {t!r}")

    async def execute(self, *args):
        async with self._lock:
            try:
                if self._w is None or self._w.is_closing():
                    await self._connect()
                self._w.write(_encode(*args))
                await self._w.drain()
                return await asyncio.wait_for(self._read(), self.timeout)
            except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, RedisError) as e:
                await self._close()
                raise RedisError(str(e) or type(e).__name__) from e

    async def _close(self):
        if self._w is not None:
            try:
                self._w.close()
            except Exception:
                pass
        self._r = self._w = None

    async def close(self):
        async with self._lock:
            await self._close()

    async def ping(self) -> bool:
        return (await self.execute("PING")) == "PONG"

    async def get(self, key: str) -> bytes | None:
        return await self.execute("GET", key)

    async def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        if ex:
            await self.execute("SET", key, value, "EX", ex)
        else:
            await self.execute("SET", key, value)

    async def delete(self, key: str) -> int:
        return await self.execute("DEL", key)
