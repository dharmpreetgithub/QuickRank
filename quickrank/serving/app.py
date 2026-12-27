"""QuickRank HTTP API (FastAPI).

Two engines behind one service:
  * quick-commerce engine: simulated dark stores with live stock, users, personalised
    IPW-LambdaMART ranking (the product being demonstrated);
  * catalog engine (optional): real Amazon ESCI catalog, 1.2M products, hybrid
    BM25 + two-tower/FAISS retrieval with a LightGBM re-ranker.

Interactive docs: /docs (OpenAPI). Demo UI: /.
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import jwt
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from starlette.concurrency import run_in_threadpool

from quickrank.artifacts import load_bundle
from quickrank.serving.auth import TokenIssuer, verify_client
from quickrank.serving.cache import CandidateCache
from quickrank.serving.inventory import BatchWriter, InventoryStore, StockEvent
from quickrank.serving.metrics import AppMetrics
from quickrank.serving.observability import setup_logging
from quickrank.serving.ratelimit import TokenBucket
from quickrank.storage import db

log = logging.getLogger("quickrank.api")
STATIC = Path(__file__).with_name("static")
# frame-ancestors allows Hugging Face to embed the Space page; scripts only from our origin (no inline JS)
CSP = ("default-src 'self'; script-src 'self' https://cdn.jsdelivr.net; "
       "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdn.jsdelivr.net; "
       "font-src https://fonts.gstatic.com; img-src 'self' data: https://fastapi.tiangolo.com; connect-src 'self'; "
       "frame-ancestors 'self' https://huggingface.co https://*.hf.space; base-uri 'none'; form-action 'self'")
SECURITY_HEADERS = [(b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer"),
                    (b"content-security-policy", CSP.encode()), (b"permissions-policy", b"camera=(), microphone=()")]
DOCS_HEADERS = [h for h in SECURITY_HEADERS if h[0] != b"content-security-policy"]
DEMO_STORE = 0


@dataclass
class Settings:
    artifacts_dir: str = field(default_factory=lambda: os.getenv("QR_ARTIFACTS", "artifacts"))
    catalog_dir: str | None = field(default_factory=lambda: os.getenv("QR_CATALOG_ARTIFACTS") or None)
    jwt_secret: str = field(default_factory=lambda: os.getenv("QR_JWT_SECRET", ""))
    redis_url: str | None = field(default_factory=lambda: os.getenv("QR_REDIS_URL") or None)
    model: str = field(default_factory=lambda: os.getenv("QR_MODEL", "ltr_clicks_ipw"))
    latency_budget_ms: float = field(default_factory=lambda: float(os.getenv("QR_LATENCY_BUDGET_MS", "80")))
    cache_ttl_s: int = field(default_factory=lambda: int(os.getenv("QR_CACHE_TTL_S", "300")))
    rate_per_s: float = field(default_factory=lambda: float(os.getenv("QR_RATE_PER_S", "20")))
    rate_burst: int = field(default_factory=lambda: int(os.getenv("QR_RATE_BURST", "40")))
    demo_enabled: bool = field(default_factory=lambda: os.getenv("QR_DEMO", "1") == "1")
    log_level: str = field(default_factory=lambda: os.getenv("QR_LOG_LEVEL", "INFO"))


# ------------------------------------------------------------------ schemas (also the OpenAPI contract)
class TokenIn(BaseModel):
    client_id: str = Field(min_length=1, max_length=64)
    client_secret: str = Field(min_length=1, max_length=256)


class TokenOut(BaseModel):
    access_token: str
    token_type: Literal["Bearer"] = "Bearer"
    expires_in: int


class DemoTokenIn(BaseModel):
    persona: Literal["regular", "vegetarian", "new"] = "regular"


class Product(BaseModel):
    product_id: int
    title: str
    brand: str
    category: str
    price_inr: float
    size: str
    veg: bool
    in_stock: bool
    score: float | None = None


class Unavailable(Product):
    substitutes: list[Product]


class QueryInterpretation(BaseModel):
    rewritten: str
    corrections: dict[str, str]
    size: dict | None
    brands: list[str]
    category: str | None = None


class SearchOut(BaseModel):
    search_id: int
    query: str
    store_id: int
    ranker: str
    results: list[Product]
    unavailable_matches: list[Unavailable] = []
    query_understanding: QueryInterpretation
    cache_hit: bool
    degraded: str | None = None
    timings_ms: dict[str, float] | None = None
    n_candidates: int | None = None


class StockEventIn(BaseModel):
    store_id: int = Field(ge=0)
    product_id: int = Field(ge=0)
    quantity: int = Field(ge=0, le=100_000)
    idempotency_key: str | None = Field(default=None, max_length=128)


class StockBatchIn(BaseModel):
    events: list[StockEventIn] = Field(min_length=1, max_length=1000)


class StockBatchOut(BaseModel):
    applied: int
    duplicates: int


class CatalogHit(BaseModel):
    product_id: str
    title: str
    brand: str
    color: str
    score: float
    retrieved_by: list[str]


class CatalogOut(BaseModel):
    query: str
    results: list[CatalogHit]
    n_candidates: int
    timings_ms: dict[str, float]
    model: str


# ------------------------------------------------------------------ middleware (pure ASGI: no per-request task overhead)
class RequestContext:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        hdrs = dict(scope.get("headers") or [])
        rid = hdrs.get(b"x-request-id", b"").decode()[:64] or uuid.uuid4().hex[:16]
        scope.setdefault("state", {})["rid"] = rid
        t0 = time.perf_counter()
        status = {"code": 500}
        docs_page = scope["path"] in ("/docs", "/redoc", "/docs/oauth2-redirect")   # Swagger UI needs inline JS

        async def _send(msg):
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]
                ms = (time.perf_counter() - t0) * 1e3
                msg.setdefault("headers", [])
                msg["headers"] = list(msg["headers"]) + [(b"x-request-id", rid.encode()),
                                                         (b"server-timing", f"app;dur={ms:.2f}".encode()),
                                                         *(DOCS_HEADERS if docs_page else SECURITY_HEADERS)]
            await send(msg)

        try:
            await self.app(scope, receive, _send)
        finally:
            ms = (time.perf_counter() - t0) * 1e3
            route = scope.get("route")
            path = getattr(route, "path", "unmatched")
            app = scope.get("app")
            m: AppMetrics | None = getattr(getattr(app, "state", None), "metrics", None)
            if m is not None:
                m.requests.labels(route=path, status=status["code"]).inc()
                m.latency.labels(route=path).observe(ms)
            if path not in ("/metrics", "/healthz", "/static"):
                log.info("request", extra={"fields": {"rid": rid, "method": scope["method"], "path": path,
                                                      "status": status["code"], "ms": round(ms, 2)}})


# ------------------------------------------------------------------ auth dependency
bearer = HTTPBearer(auto_error=False)


def require(*scopes: str):
    """Dependency: valid JWT with at least one of `scopes`, and within the caller's rate limit."""
    async def dep(request: Request, cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> dict:
        st = request.app.state
        if cred is None:
            raise HTTPException(401, "missing bearer token", headers={"WWW-Authenticate": "Bearer"})
        try:
            claims = st.issuer.verify(cred.credentials)
        except jwt.InvalidTokenError as e:
            raise HTTPException(401, f"invalid token: {type(e).__name__}", headers={"WWW-Authenticate": "Bearer"}) from e
        granted = set(claims.get("scope", "").split())
        if not granted.intersection(scopes):
            raise HTTPException(403, f"one of scopes {list(scopes)} required")
        ok, wait = st.limiter.allow(claims["sub"])
        if not ok:
            st.metrics.rate_limited.inc()
            raise HTTPException(429, "too many requests", headers={"Retry-After": str(max(1, int(np.ceil(wait))))})
        claims["_scopes"] = granted
        return claims
    return dep


# ------------------------------------------------------------------ app factory
def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        setup_logging(settings.log_level)
        st = app.state
        t0 = time.perf_counter()
        st.settings = settings
        st.metrics = AppMetrics()
        st.issuer = TokenIssuer(settings.jwt_secret)
        if os.getenv("QR_JWT_SECRET_GENERATED") == "1":
            log.warning("QR_JWT_SECRET was not set; using a per-process random key (tokens die on restart)")
        st.bundle = await asyncio.to_thread(load_bundle, settings.artifacts_dir, settings.model)
        p = st.bundle.products
        st.product_rows = [{"product_id": int(r.product_id), "title": r.title, "brand": r.brand,
                            "category": r.category, "price_inr": float(r.price), "size": r.size_text,
                            "veg": bool(r.veg)} for r in p.itertuples()]
        st.brand_names = dict(zip(p.brand_id.astype(int), p.brand))
        st.conn = db.connect(f"{settings.artifacts_dir}/quickrank.db")
        qty, ver = db.read_inventory(st.conn, st.bundle.n_stores, len(p))
        st.inventory = InventoryStore(qty, ver)
        st.baseline_qty = qty.copy()
        st.limiter = TokenBucket(settings.rate_per_s, settings.rate_burst)
        st.ip_limiter = TokenBucket(1.0, 10)
        redis = Redis.from_url(settings.redis_url, socket_timeout=0.05, socket_connect_timeout=0.2) \
            if settings.redis_url else None
        st.cache = CandidateCache(index_version=settings.model, redis=redis, ttl_s=settings.cache_ttl_s,
                                  metrics=st.metrics)
        # each writer gets its own connection: two threads must never interleave statements (or a BEGIN) on one
        dbp = f"{settings.artifacts_dir}/quickrank.db"
        st.inv_writer = BatchWriter(db.connect(dbp), db.apply_inventory_events, "inventory", metrics=st.metrics)
        st.search_log = BatchWriter(db.connect(dbp), db.write_online_searches, "search_log", max_queue=20_000,
                                    metrics=st.metrics)
        st.inv_writer.start()
        st.search_log.start()
        start = (st.conn.execute("SELECT COALESCE(MAX(session_id), 0) FROM search_sessions").fetchone()[0] or 0) + 1
        st.session_seq = itertools.count(max(start, 10_000_000))
        st.personas = _personas(st.bundle)
        st.store_names = {int(i): f"{n}, {c}" for i, n, c in
                          st.conn.execute("SELECT store_id, name, city FROM stores ORDER BY store_id")}
        st.catalog = None
        if settings.catalog_dir:
            from quickrank.serving.catalog_engine import CatalogEngine
            st.catalog = await asyncio.to_thread(CatalogEngine.load, settings.catalog_dir)
        log.info("ready", extra={"fields": {"startup_ms": round((time.perf_counter() - t0) * 1e3),
                                            "products": len(p), "model": settings.model, "redis": bool(redis),
                                            "catalog": st.catalog.size if st.catalog else 0}})
        yield
        await st.inv_writer.drain_and_stop()
        await st.search_log.drain_and_stop()
        st.inv_writer.conn.close()
        st.search_log.conn.close()
        if redis:
            await redis.aclose()
        st.conn.close()

    app = FastAPI(title="QuickRank", version="2.0.0", lifespan=lifespan,
                  description="Personalised, stock-aware product search for quick commerce, plus a real-catalog "
                              "(Amazon ESCI) hybrid retrieval engine. Quick-commerce data is simulated; see README.")
    app.add_middleware(RequestContext)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_req: Request, exc: RequestValidationError):
        msgs = [f"{'.'.join(str(x) for x in e.get('loc', [])[1:])}: {e.get('msg')}" for e in exc.errors()][:5]
        return JSONResponse({"error": {"code": "invalid_request", "message": "; ".join(msgs)}}, 422)

    @app.exception_handler(HTTPException)
    async def http_error(_req: Request, exc: HTTPException):
        code = {401: "unauthorized", 403: "forbidden", 404: "not_found", 422: "invalid_request",
                429: "rate_limited", 503: "overloaded"}.get(exc.status_code, "error")
        return JSONResponse({"error": {"code": code, "message": exc.detail}}, exc.status_code, headers=exc.headers)

    # ---------------------------------------------------------------- auth
    @app.post("/v1/auth/token", response_model=TokenOut, tags=["auth"])
    async def token(body: TokenIn, request: Request):
        st = request.app.state
        p = await run_in_threadpool(verify_client, st.conn, body.client_id, body.client_secret)
        if p is None:
            raise HTTPException(401, "bad client credentials")
        return TokenOut(access_token=st.issuer.issue(p), expires_in=st.issuer.ttl)

    @app.post("/v1/demo/token", response_model=TokenOut, tags=["demo"])
    async def demo_token(body: DemoTokenIn, request: Request):
        """Short-lived token for the public demo: read-only search plus stock changes in the demo store only."""
        st = request.app.state
        if not st.settings.demo_enabled:
            raise HTTPException(404, "demo disabled")
        ip = request.client.host if request.client else "unknown"
        ok, wait = st.ip_limiter.allow(ip)
        if not ok:
            raise HTTPException(429, "too many demo tokens", headers={"Retry-After": str(max(1, int(wait)))})
        uid = st.personas[body.persona]["user_id"]
        tok = st.issuer.issue({"client_id": f"demo-{uuid.uuid4().hex[:10]}", "scopes": ["search:read", "inventory:demo"],
                               "user_id": uid})
        return TokenOut(access_token=tok, expires_in=st.issuer.ttl)

    # ---------------------------------------------------------------- quick-commerce search
    @app.get("/v1/search", response_model=SearchOut, response_model_exclude_none=True, tags=["search"])
    async def search(request: Request, q: str = Query(min_length=1, max_length=100),
                     store_id: int = Query(ge=0), limit: int = Query(20, ge=1, le=50), debug: bool = False,
                     ranker: Literal["ltr", "hybrid"] = "ltr", claims: dict = Depends(require("search:read"))):
        st = request.app.state
        if store_id >= st.inventory.n_stores:
            raise HTTPException(404, "store_id not found")
        user = claims.get("uid")
        eng = st.bundle.engine
        t0 = time.perf_counter()
        pq = eng.qu.parse(q)
        t_qu = (time.perf_counter() - t0) * 1e3
        key = pq.cache_key()
        cand = await st.cache.get(key)
        cache_hit = cand is not None
        if cand is None:
            cand = await run_in_threadpool(eng.retriever.retrieve, pq)
            await st.cache.set(key, cand)
        t_ret = (time.perf_counter() - t0) * 1e3 - t_qu
        stock = st.inventory.in_stock(store_id)
        budget = st.settings.latency_budget_ms
        res = None
        try:
            res = await asyncio.wait_for(
                run_in_threadpool(eng.search, q, user, stock, limit, ranker, "demote",
                                  budget - (time.perf_counter() - t0) * 1e3, cand, pq), timeout=budget * 2 / 1e3)
        except TimeoutError:
            st.metrics.degraded.labels(reason="timeout").inc()
        qty = st.inventory.qty[store_id]

        def prod(pid, score=None):
            return Product(**st.product_rows[pid], in_stock=bool(qty[pid] > 0),
                           score=None if score is None else round(float(score), 4))
        if res is None:
            ids = cand.ids[stock[cand.ids]][:limit]
            items = [prod(int(p)) for p in ids]
            degraded = "timeout"
        else:
            ids = res.ids
            items = [prod(int(p), res.scores[i]) for i, p in enumerate(ids)]
            degraded = res.degraded
            # parsing and retrieval ran here (cache in front of retrieval), not inside engine.search
            res.timings_ms["query_understanding"] = t_qu
            res.timings_ms["retrieval"] = t_ret
            res.timings_ms["total"] = (time.perf_counter() - t0) * 1e3
            if degraded:
                st.metrics.degraded.labels(reason=degraded).inc()
            for stage, ms in res.timings_ms.items():
                st.metrics.stage.labels(engine="quickcommerce", stage=stage).observe(ms)
        shown = set(int(x) for x in ids)
        unavailable = []
        if res is not None:
            for p in [int(x) for x in res.unavailable_exact if int(x) not in shown][:2]:
                subs = [prod(int(s)) for s in eng.substitutes(p, stock, 2)]
                unavailable.append(Unavailable(**prod(p).model_dump(), substitutes=subs))
        cat = st.bundle.retrieval["categories"][pq.category_id] if pq.category_id is not None else None
        sid = next(st.session_seq)
        st.search_log.offer((sid, user, store_id, q, f"online:{st.settings.model}:{ranker}", [int(x) for x in ids]))
        return SearchOut(
            search_id=sid, query=q, store_id=store_id, ranker=ranker, results=items, unavailable_matches=unavailable,
            query_understanding=QueryInterpretation(
                rewritten=pq.rewritten, corrections=pq.corrections, category=cat,
                size=None if pq.size is None else {"value": pq.size.value, "unit": pq.size.unit},
                brands=[st.brand_names[b] for b in pq.brand_ids]),
            cache_hit=cache_hit, degraded=degraded,
            timings_ms={k: round(v, 3) for k, v in res.timings_ms.items()} if (debug and res) else None,
            n_candidates=res.n_candidates if (debug and res) else None)

    @app.get("/v1/products/{pid}/substitutes", tags=["search"])
    async def substitutes(request: Request, pid: int = PathParam(ge=0), store_id: int = Query(ge=0),
                          claims: dict = Depends(require("search:read"))):
        st = request.app.state
        if pid >= len(st.product_rows) or store_id >= st.inventory.n_stores:
            raise HTTPException(404, "unknown product or store")
        stock = st.inventory.in_stock(store_id)
        qty = st.inventory.qty[store_id]
        subs = st.bundle.engine.substitutes(pid, stock, 5)
        return {"product": {**st.product_rows[pid], "in_stock": bool(qty[pid] > 0)},
                "substitutes": [{**st.product_rows[int(s)], "in_stock": bool(qty[s] > 0)} for s in subs]}

    # ---------------------------------------------------------------- inventory stream
    @app.post("/v1/inventory/events", response_model=StockBatchOut, status_code=202, tags=["inventory"])
    async def inventory_events(batch: StockBatchIn, request: Request,
                               claims: dict = Depends(require("inventory:write", "inventory:demo"))):
        st = request.app.state
        demo_only = "inventory:write" not in claims["_scopes"]
        n_p = st.inventory.qty.shape[1]
        bad = [i for i, e in enumerate(batch.events) if e.store_id >= st.inventory.n_stores or e.product_id >= n_p]
        if bad:
            raise HTTPException(422, f"unknown store/product at positions {bad[:10]}")
        if demo_only and any(e.store_id != DEMO_STORE for e in batch.events):
            raise HTTPException(403, f"demo tokens may only change stock in store {DEMO_STORE}")
        if st.inv_writer.queue.qsize() + len(batch.events) > st.inv_writer.queue.maxsize:
            raise HTTPException(503, "inventory queue full, retry later", headers={"Retry-After": "1"})
        applied = dup = 0
        for e in batch.events:
            ok, delta = st.inventory.apply(StockEvent(e.store_id, e.product_id, e.quantity, e.idempotency_key))
            if not ok:
                dup += 1
                continue
            applied += 1
            if not demo_only:        # demo changes stay in memory; they are never persisted
                st.inv_writer.offer((e.idempotency_key, e.store_id, e.product_id, delta, e.quantity))
        st.metrics.inventory.labels(result="applied").inc(applied)
        st.metrics.inventory.labels(result="duplicate").inc(dup)
        return StockBatchOut(applied=applied, duplicates=dup)

    @app.post("/v1/demo/reset", tags=["demo"])
    async def demo_reset(request: Request, claims: dict = Depends(require("inventory:demo", "inventory:write"))):
        st = request.app.state
        st.inventory.qty[DEMO_STORE] = st.baseline_qty[DEMO_STORE]
        st.inventory.version[DEMO_STORE] += 1
        return {"store_id": DEMO_STORE, "restored": True}

    # ---------------------------------------------------------------- real-catalog search (ESCI)
    @app.get("/v1/catalog/search", response_model=CatalogOut, tags=["catalog"])
    async def catalog_search(request: Request, q: str = Query(min_length=1, max_length=200),
                             k: int = Query(20, ge=1, le=50), claims: dict = Depends(require("search:read"))):
        st = request.app.state
        if st.catalog is None:
            raise HTTPException(404, "catalog engine not loaded on this deployment")
        r = await run_in_threadpool(st.catalog.search, q, k)
        for stage, ms in r["timings_ms"].items():
            st.metrics.stage.labels(engine="catalog", stage=stage).observe(ms)
        return CatalogOut(**r)

    # ---------------------------------------------------------------- meta, ops
    @app.get("/v1/meta", tags=["demo"])
    async def meta(request: Request):
        st = request.app.state
        stores = [{"store_id": int(s), "name": n + (" (demo store, editable)" if s == DEMO_STORE else "")}
                  for s, n in st.store_names.items()] if hasattr(st, "store_names") else []
        return {"stores": stores or [{"store_id": i, "name": f"store {i}"} for i in range(st.inventory.n_stores)],
                "personas": {k: {kk: vv for kk, vv in v.items() if kk != "user_id"} for k, v in st.personas.items()},
                "demo_store": DEMO_STORE, "model": st.settings.model,
                "catalog_enabled": st.catalog is not None,
                "catalog_size": st.catalog.size if st.catalog else 0,
                "reports": _reports(st.settings)}

    from quickrank.serving.assistant_api import build_router
    app.include_router(build_router(require))

    @app.get("/healthz", tags=["ops"])
    async def healthz():
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"])
    async def readyz(request: Request):
        st = request.app.state
        checks = {"model_loaded": st.bundle.engine.model is not None, "catalog": st.catalog is not None}
        try:
            st.conn.execute("SELECT 1").fetchone()
            checks["database"] = True
        except Exception:
            checks["database"] = False
        checks["redis"] = "disabled" if st.cache.redis is None else st.cache.breaker.state
        ok = checks["model_loaded"] and checks["database"]
        return JSONResponse({"ready": ok, "checks": checks}, status_code=200 if ok else 503)

    @app.get("/metrics", tags=["ops"])
    async def metrics(request: Request):
        st = request.app.state
        st.metrics.queue.labels(writer="inventory").set(st.inv_writer.queue.qsize())
        st.metrics.queue.labels(writer="search_log").set(st.search_log.queue.qsize())
        st.metrics.l1_items.set(len(st.cache.l1))
        return Response(st.metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon():
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" fill="#14201b"/>'
               '<path d="M8 22V10h7a5 5 0 0 1 0 10h-3l6 5" stroke="#eef3f0" stroke-width="3" fill="none"/></svg>')
        return Response(svg, media_type="image/svg+xml")

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def _personas(bundle) -> dict:
    """Pick demo users deterministically from logged behaviour (never from simulator hidden truth)."""
    s = bundle.engine.stats
    buys = s.u_buy
    nonveg = s.u_nonveg_buy / np.maximum(buys, 1)
    order = np.argsort(-buys, kind="stable")
    regular = int(next(u for u in order if nonveg[u] > 0.05))
    veg = int(next(u for u in order if nonveg[u] == 0 and buys[u] >= 10))
    return {"regular": {"user_id": regular, "label": "Regular shopper", "purchases": int(buys[regular])},
            "vegetarian": {"user_id": veg, "label": "Vegetarian shopper", "purchases": int(buys[veg]), "veg": True},
            "new": {"user_id": None, "label": "New user (no history)", "purchases": 0}}


def _reports(settings: Settings) -> dict:
    """Evaluation reports for the UI. ESCI reports live in an `esci/` folder next to the catalog
    and simulator folders (artifacts/{quickcommerce,catalog,esci}); the catalog index itself is optional."""
    import json
    roots = [Path(settings.artifacts_dir).parent / "esci"]
    if settings.catalog_dir:
        roots.insert(0, Path(settings.catalog_dir).parent / "esci")
    out = {}
    try:
        out["simulator_eval"] = json.loads((Path(settings.artifacts_dir) / "eval_report.json").read_text())
    except (OSError, ValueError):
        pass
    for name, fname in [("esci_ranking", "ranking_report.json"), ("esci_retrieval", "retrieval_report.json")]:
        for root in roots:
            try:
                out[name] = json.loads((root / fname).read_text())
                break
            except (OSError, ValueError):
                continue
    return out
