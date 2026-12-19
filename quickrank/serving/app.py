"""QuickRank HTTP API (ASGI, Starlette).

Endpoints
  POST /v1/auth/token                   client-credentials -> JWT
  GET  /v1/search?q=&store_id=&limit=   personalised, stock-aware product search   [scope search:read]
  GET  /v1/products/{id}/substitutes    in-stock alternatives at a dark store       [scope search:read]
  POST /v1/inventory/events             stock updates from the warehouse system     [scope inventory:write]
  GET  /healthz  /readyz  /metrics

Run:  uvicorn quickrank.serving.app:create_app --factory --port 8000
"""
from __future__ import annotations

import asyncio
import itertools
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass

import jwt
import numpy as np
from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

from quickrank.artifacts import load_bundle
from quickrank.serving.auth import TokenIssuer, verify_client
from quickrank.serving.cache import CandidateCache
from quickrank.serving.inventory import BatchWriter, InventoryStore, StockEvent
from quickrank.serving.observability import Metrics, setup_logging
from quickrank.serving.ratelimit import TokenBucket
from quickrank.serving.resp import AsyncRedis
from quickrank.storage import db

log = logging.getLogger("quickrank.api")


@dataclass
class Settings:
    artifacts_dir: str = os.getenv("QR_ARTIFACTS", "artifacts")
    jwt_secret: str = os.getenv("QR_JWT_SECRET", "")
    redis_url: str | None = os.getenv("QR_REDIS_URL") or None
    model: str = os.getenv("QR_MODEL", "ltr_clicks_ipw")
    latency_budget_ms: float = float(os.getenv("QR_LATENCY_BUDGET_MS", "80"))
    cache_ttl_s: int = int(os.getenv("QR_CACHE_TTL_S", "300"))
    rate_per_s: float = float(os.getenv("QR_RATE_PER_S", "20"))
    rate_burst: int = int(os.getenv("QR_RATE_BURST", "40"))
    log_level: str = os.getenv("QR_LOG_LEVEL", "INFO")


# ------------------------------------------------------------------ schemas
class SearchParams(BaseModel):
    q: str = Field(min_length=1, max_length=100)
    store_id: int = Field(ge=0)
    limit: int = Field(default=20, ge=1, le=50)
    debug: bool = False


class StockEventIn(BaseModel):
    store_id: int = Field(ge=0)
    product_id: int = Field(ge=0)
    quantity: int = Field(ge=0, le=100_000)
    idempotency_key: str | None = Field(default=None, max_length=128)


class StockBatchIn(BaseModel):
    events: list[StockEventIn] = Field(min_length=1, max_length=1000)


class TokenIn(BaseModel):
    client_id: str = Field(min_length=1, max_length=64)
    client_secret: str = Field(min_length=1, max_length=256)


def error(status: int, code: str, msg: str, **headers) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": msg}}, status_code=status, headers=headers or None)


# ------------------------------------------------------------------ middleware
class RequestContext(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.rid = rid
        t0 = time.perf_counter()
        status = 500
        try:
            resp = await call_next(request)
            status = resp.status_code
        except Exception:
            log.exception("unhandled error", extra={"fields": {"rid": rid, "path": request.url.path}})
            resp = error(500, "internal", "internal error")
        ms = (time.perf_counter() - t0) * 1e3
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        m: Metrics = request.app.state.metrics
        m.inc("http_requests_total", route=path, status=status)
        m.observe("http_request_duration_ms", ms, route=path)
        resp.headers["x-request-id"] = rid
        resp.headers["server-timing"] = f"app;dur={ms:.2f}"
        if path != "/metrics":
            log.info("request", extra={"fields": {"rid": rid, "method": request.method, "path": path,
                                                  "status": status, "ms": round(ms, 2)}})
        return resp


def principal(request: Request, scope: str) -> dict | JSONResponse:
    h = request.headers.get("authorization", "")
    if not h.lower().startswith("bearer "):
        return error(401, "unauthorized", "missing bearer token", **{"www-authenticate": "Bearer"})
    try:
        claims = request.app.state.issuer.verify(h[7:])
    except jwt.InvalidTokenError as e:
        return error(401, "unauthorized", f"invalid token: {type(e).__name__}", **{"www-authenticate": "Bearer"})
    if scope not in claims.get("scope", "").split():
        return error(403, "forbidden", f"scope '{scope}' required")
    ok, wait = request.app.state.limiter.allow(claims["sub"])
    if not ok:
        request.app.state.metrics.inc("rate_limited_total")
        return error(429, "rate_limited", "too many requests", **{"retry-after": str(max(1, int(np.ceil(wait))))})
    return claims


# ------------------------------------------------------------------ handlers
async def token(request: Request):
    try:
        body = TokenIn.model_validate(await request.json())
    except (ValidationError, ValueError) as e:
        return error(422, "invalid_request", str(e)[:300])
    st = request.app.state
    p = await run_in_threadpool(verify_client, st.conn, body.client_id, body.client_secret)
    if p is None:
        return error(401, "invalid_client", "bad client credentials")
    return JSONResponse({"access_token": st.issuer.issue(p), "token_type": "Bearer", "expires_in": st.issuer.ttl})


def _product_json(b, pid: int, stock_qty: int, score: float | None = None) -> dict:
    # product rows are pre-rendered once at startup (pandas row access is ~50 us; this is a dict copy)
    d = {**b.product_rows[pid], "in_stock": bool(stock_qty > 0)}
    if score is not None:
        d["score"] = round(float(score), 4)
    return d


async def search(request: Request):
    claims = principal(request, "search:read")
    if isinstance(claims, JSONResponse):
        return claims
    st = request.app.state
    try:
        params = SearchParams.model_validate(dict(request.query_params))
    except ValidationError as e:
        return error(422, "invalid_request", str(e)[:300])
    if params.store_id >= st.inventory.n_stores:
        return error(404, "unknown_store", "store_id not found")
    user = claims.get("uid")
    eng = st.bundle.engine
    t0 = time.perf_counter()
    pq = eng.qu.parse(params.q)
    key = pq.cache_key()
    cand = await st.cache.get(key)
    cache_hit = cand is not None
    if cand is None:
        cand = await run_in_threadpool(eng.retriever.retrieve, pq)
        await st.cache.set(key, cand)
    stock = st.inventory.in_stock(params.store_id)
    budget = st.settings.latency_budget_ms
    try:
        res = await asyncio.wait_for(
            run_in_threadpool(eng.search, params.q, user, stock, params.limit, "ltr", "demote",
                              budget - (time.perf_counter() - t0) * 1e3, cand, pq),
            timeout=budget * 2 / 1e3)
    except asyncio.TimeoutError:
        # ranking took too long: serve first-stage order rather than an error
        st.metrics.inc("search_degraded_total", reason="timeout")
        ids = cand.ids[stock[cand.ids]][: params.limit]
        res = None
    qty = st.inventory.qty[params.store_id]
    if res is not None:
        ids = res.ids
        if res.degraded:
            st.metrics.inc("search_degraded_total", reason=res.degraded)
        for stage, ms in res.timings_ms.items():
            st.metrics.observe("search_stage_ms", ms, stage=stage)
    items = [_product_json(st.bundle, int(p), int(qty[p]), (res.scores[i] if res is not None else None))
             for i, p in enumerate(ids)]
    body = {"query": params.q, "store_id": params.store_id, "results": items,
            "query_understanding": {"rewritten": pq.rewritten, "corrections": pq.corrections,
                                    "size": None if pq.size is None else {"value": pq.size.value, "unit": pq.size.unit},
                                    "brands": [st.brand_names[b] for b in pq.brand_ids]},
            "cache_hit": cache_hit, "degraded": None if res is not None else "timeout"}
    if res is not None:
        body["degraded"] = res.degraded
        oos = [int(p) for p in res.unavailable_exact if p not in set(ids.tolist())]
        if oos:
            body["unavailable_matches"] = [
                {**_product_json(st.bundle, p, 0),
                 "substitutes": [_product_json(st.bundle, int(s), int(qty[s]))
                                 for s in eng.substitutes(p, stock, 2)]} for p in oos[:2]]
        if params.debug:
            body["timings_ms"] = {k: round(v, 3) for k, v in res.timings_ms.items()}
            body["n_candidates"] = res.n_candidates
    sid = next(st.session_seq)
    st.search_log.offer((sid, user, params.store_id, params.q, f"online:{st.settings.model}", ids.tolist()))
    body["search_id"] = sid
    return JSONResponse(body)


async def substitutes(request: Request):
    claims = principal(request, "search:read")
    if isinstance(claims, JSONResponse):
        return claims
    st = request.app.state
    try:
        pid = int(request.path_params["pid"])
        store = int(request.query_params.get("store_id", "-1"))
    except ValueError:
        return error(422, "invalid_request", "product id and store_id must be integers")
    if not (0 <= pid < len(st.bundle.products)) or not (0 <= store < st.inventory.n_stores):
        return error(404, "not_found", "unknown product or store")
    stock = st.inventory.in_stock(store)
    qty = st.inventory.qty[store]
    subs = st.bundle.engine.substitutes(pid, stock, 5)
    return JSONResponse({"product": _product_json(st.bundle, pid, int(qty[pid])),
                         "substitutes": [_product_json(st.bundle, int(s), int(qty[s])) for s in subs]})


async def inventory_events(request: Request):
    claims = principal(request, "inventory:write")
    if isinstance(claims, JSONResponse):
        return claims
    st = request.app.state
    try:
        batch = StockBatchIn.model_validate(await request.json())
    except (ValidationError, ValueError) as e:
        return error(422, "invalid_request", str(e)[:300])
    n_p = st.inventory.qty.shape[1]
    bad = [i for i, e in enumerate(batch.events) if e.store_id >= st.inventory.n_stores or e.product_id >= n_p]
    if bad:
        return error(422, "invalid_request", f"unknown store/product at positions {bad[:10]}")
    if st.inv_writer.queue.qsize() + len(batch.events) > st.inv_writer.queue.maxsize:
        return error(503, "overloaded", "inventory queue full, retry later", **{"retry-after": "1"})
    applied = duplicates = 0
    for e in batch.events:
        ok, delta = st.inventory.apply(StockEvent(e.store_id, e.product_id, e.quantity, e.idempotency_key))
        if not ok:
            duplicates += 1
            continue
        applied += 1
        st.inv_writer.offer((e.idempotency_key, e.store_id, e.product_id, delta, e.quantity))
    st.metrics.inc("inventory_events_total", applied, result="applied")
    st.metrics.inc("inventory_events_total", duplicates, result="duplicate")
    return JSONResponse({"applied": applied, "duplicates": duplicates}, status_code=202)


async def healthz(_request: Request):
    return JSONResponse({"status": "ok"})


async def readyz(request: Request):
    st = request.app.state
    checks = {"model_loaded": st.bundle.engine.model is not None}
    try:
        st.conn.execute("SELECT 1").fetchone()
        checks["database"] = True
    except Exception:
        checks["database"] = False
    checks["redis"] = "disabled" if st.cache.redis is None else st.cache.breaker.state
    ok = checks["model_loaded"] and checks["database"]
    return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)


async def metrics(request: Request):
    st = request.app.state
    st.metrics.set_gauge("inventory_queue_depth", st.inv_writer.queue.qsize())
    st.metrics.set_gauge("search_log_queue_depth", st.search_log.queue.qsize())
    st.metrics.set_gauge("candidate_cache_l1_items", len(st.cache.l1))
    return PlainTextResponse(st.metrics.render(), media_type="text/plain; version=0.0.4")


# ------------------------------------------------------------------ app factory
def create_app(settings: Settings | None = None) -> Starlette:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: Starlette):
        setup_logging(settings.log_level)
        st = app.state
        t0 = time.perf_counter()
        st.settings = settings
        st.metrics = Metrics()
        st.issuer = TokenIssuer(settings.jwt_secret)
        st.bundle = await asyncio.to_thread(load_bundle, settings.artifacts_dir, settings.model)
        p = st.bundle.products
        st.bundle.product_rows = [
            {"product_id": int(r.product_id), "title": r.title, "brand": r.brand, "category": r.category,
             "price_inr": float(r.price), "size": r.size_text, "veg": bool(r.veg)} for r in p.itertuples()]
        st.brand_names = dict(zip(p.brand_id.astype(int), p.brand))
        st.conn = db.connect(f"{settings.artifacts_dir}/quickrank.db")
        qty, ver = db.read_inventory(st.conn, st.bundle.n_stores, len(st.bundle.products))
        st.inventory = InventoryStore(qty, ver)
        st.limiter = TokenBucket(settings.rate_per_s, settings.rate_burst)
        redis = AsyncRedis.from_url(settings.redis_url) if settings.redis_url else None
        st.cache = CandidateCache(index_version=settings.model, redis=redis, ttl_s=settings.cache_ttl_s,
                                  metrics=st.metrics)
        st.inv_writer = BatchWriter(st.conn, db.apply_inventory_events, "inventory", metrics=st.metrics)
        st.search_log = BatchWriter(st.conn, db.write_online_searches, "search_log", max_queue=20_000,
                                    metrics=st.metrics)
        st.inv_writer.start()
        st.search_log.start()
        start = (st.conn.execute("SELECT COALESCE(MAX(session_id), 0) FROM search_sessions").fetchone()[0] or 0) + 1
        st.session_seq = itertools.count(max(start, 10_000_000))
        log.info("ready", extra={"fields": {"startup_ms": round((time.perf_counter() - t0) * 1e3),
                                            "products": len(st.bundle.products), "model": settings.model,
                                            "redis": bool(redis)}})
        yield
        await st.inv_writer.drain_and_stop()
        await st.search_log.drain_and_stop()
        if redis:
            await redis.close()
        st.conn.close()

    routes = [
        Route("/v1/auth/token", token, methods=["POST"]),
        Route("/v1/search", search, methods=["GET"]),
        Route("/v1/products/{pid}/substitutes", substitutes, methods=["GET"]),
        Route("/v1/inventory/events", inventory_events, methods=["POST"]),
        Route("/healthz", healthz),
        Route("/readyz", readyz),
        Route("/metrics", metrics),
    ]
    return Starlette(routes=routes, middleware=[Middleware(RequestContext)], lifespan=lifespan)
