"""Minimal in-process ASGI test client (httpx, which Starlette's TestClient needs, isn't installed)."""
from __future__ import annotations

import asyncio
import json
from urllib.parse import urlencode


class ASGIClient:
    def __init__(self, app):
        self.app = app
        self._lifespan_q: asyncio.Queue | None = None
        self._task = None

    async def __aenter__(self):
        self._lifespan_q = asyncio.Queue()
        self._started = asyncio.get_running_loop().create_future()
        self._stopped = asyncio.get_running_loop().create_future()

        async def receive():
            return await self._lifespan_q.get()

        async def send(msg):
            if msg["type"] == "lifespan.startup.complete":
                self._started.set_result(True)
            elif msg["type"] == "lifespan.startup.failed":
                self._started.set_exception(RuntimeError(msg.get("message")))
            elif msg["type"].startswith("lifespan.shutdown"):
                self._stopped.set_result(True)

        self._task = asyncio.create_task(self.app({"type": "lifespan", "asgi": {"version": "3.0"}, "state": {}},
                                                  receive, send))
        await self._lifespan_q.put({"type": "lifespan.startup"})
        await self._started
        return self

    async def __aexit__(self, *exc):
        await self._lifespan_q.put({"type": "lifespan.shutdown"})
        await self._stopped
        await self._task

    async def request(self, method: str, path: str, params: dict | None = None, json_body=None,
                      headers: dict | None = None):
        body = b"" if json_body is None else json.dumps(json_body).encode()
        hdrs = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
        if json_body is not None:
            hdrs.append((b"content-type", b"application/json"))
        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method,
                 "path": path, "raw_path": path.encode(), "query_string": urlencode(params or {}).encode(),
                 "headers": hdrs, "scheme": "http", "server": ("test", 80), "client": ("127.0.0.1", 1234),
                 "root_path": "", "app": self.app}
        sent = False
        out = {"status": None, "headers": {}, "body": b""}

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await asyncio.sleep(3600)

        async def send(msg):
            if msg["type"] == "http.response.start":
                out["status"] = msg["status"]
                out["headers"] = {k.decode(): v.decode() for k, v in msg["headers"]}
            elif msg["type"] == "http.response.body":
                out["body"] += msg.get("body", b"")

        await self.app(scope, receive, send)
        return Response(out["status"], out["headers"], out["body"])

    async def get(self, path, **kw):
        return await self.request("GET", path, **kw)

    async def post(self, path, **kw):
        return await self.request("POST", path, **kw)


class Response:
    def __init__(self, status, headers, body):
        self.status_code, self.headers, self.content = status, headers, body

    def json(self):
        return json.loads(self.content)

    @property
    def text(self):
        return self.content.decode()
