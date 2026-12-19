"""End-to-end API tests against artifacts produced by a small (--quick) pipeline run."""
import asyncio
import logging
import os
from pathlib import Path

import numpy as np
import pytest

from quickrank.serving.app import Settings, create_app
from quickrank.serving.auth import create_client
from quickrank.storage import db
from tests.asgi import ASGIClient

SECRET = "t" * 48


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    existing = os.getenv("QR_TEST_ARTIFACTS")
    if existing:
        return Path(existing)
    from quickrank import pipeline
    out = tmp_path_factory.mktemp("art")
    logging.getLogger("quickrank.pipeline").setLevel(logging.WARNING)
    pipeline.run(out, quick=True)
    return out


@pytest.fixture(scope="session")
def creds(artifacts):
    conn = db.connect(artifacts / "quickrank.db")
    s1 = create_client(conn, "shopper", ["search:read"], user_id=7)
    s2 = create_client(conn, "wms", ["inventory:write"])
    conn.close()
    return {"shopper": s1, "wms": s2}


def run(coro):
    return asyncio.run(coro)


async def _token(c, cid, secret):
    r = await c.post("/v1/auth/token", json_body={"client_id": cid, "client_secret": secret})
    assert r.status_code == 200, r.text
    return {"authorization": f"Bearer {r.json()['access_token']}"}


def _app(artifacts, **kw):
    return create_app(Settings(artifacts_dir=str(artifacts), jwt_secret=SECRET, redis_url=None, **kw))


def test_auth_required_and_scoped(artifacts, creds):
    async def go():
        async with ASGIClient(_app(artifacts)) as c:
            assert (await c.get("/v1/search", params={"q": "milk", "store_id": 0})).status_code == 401
            bad = await c.post("/v1/auth/token", json_body={"client_id": "shopper", "client_secret": "nope"})
            assert bad.status_code == 401
            h_wms = await _token(c, "wms", creds["wms"])
            r = await c.get("/v1/search", params={"q": "milk", "store_id": 0}, headers=h_wms)
            assert r.status_code == 403
            r = await c.get("/v1/search", params={"q": "milk", "store_id": 0},
                            headers={"authorization": "Bearer abc.def.ghi"})
            assert r.status_code == 401
    run(go())


def test_search_returns_in_stock_relevant_results(artifacts, creds):
    async def go():
        async with ASGIClient(_app(artifacts)) as c:
            h = await _token(c, "shopper", creds["shopper"])
            r = await c.get("/v1/search", params={"q": "doodh 1 litre", "store_id": 3, "debug": "true"}, headers=h)
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["query_understanding"]["rewritten"] == "milk"
            assert body["query_understanding"]["size"] == {"value": 1000.0, "unit": "ml"}
            res = body["results"]
            assert len(res) == 20 and all(x["in_stock"] for x in res)
            assert sum("Milk" in x["title"] for x in res[:5]) == 5
            assert any(x["size"] == "1 l" for x in res[:5])
            assert body["timings_ms"]["total"] > 0 and r.headers["x-request-id"]
            r2 = await c.get("/v1/search", params={"q": "mlik", "store_id": 3}, headers=h)
            assert r2.json()["query_understanding"]["corrections"] == {"mlik": "milk"}
            # same normalised query -> served from the candidate cache
            r3 = await c.get("/v1/search", params={"q": "Doodh 1L", "store_id": 5}, headers=h)
            assert r3.json()["cache_hit"] is True
            bad = await c.get("/v1/search", params={"q": "", "store_id": 0}, headers=h)
            assert bad.status_code == 422
            nostore = await c.get("/v1/search", params={"q": "milk", "store_id": 9999}, headers=h)
            assert nostore.status_code == 404
    run(go())


def test_inventory_event_takes_effect_on_next_search(artifacts, creds):
    async def go():
        async with ASGIClient(_app(artifacts)) as c:
            hs = await _token(c, "shopper", creds["shopper"])
            hw = await _token(c, "wms", creds["wms"])
            q = {"q": "bread", "store_id": 2}
            top = (await c.get("/v1/search", params=q, headers=hs)).json()["results"][0]["product_id"]
            ev = {"events": [{"store_id": 2, "product_id": top, "quantity": 0, "idempotency_key": f"oos-{top}"}]}
            r = await c.post("/v1/inventory/events", json_body=ev, headers=hw)
            assert r.status_code == 202 and r.json() == {"applied": 1, "duplicates": 0}
            again = await c.post("/v1/inventory/events", json_body=ev, headers=hw)
            assert again.json() == {"applied": 0, "duplicates": 1}
            body = (await c.get("/v1/search", params=q, headers=hs)).json()
            ids = [x["product_id"] for x in body["results"]]
            assert top not in ids
            # the item was an exact match, so the response explains it and offers substitutes
            um = body.get("unavailable_matches", [])
            assert any(u["product_id"] == top and u["substitutes"] for u in um)
            assert all(s["in_stock"] for u in um for s in u["substitutes"])
            await asyncio.sleep(0.4)       # let the write-behind flush
        conn = db.connect(artifacts / "quickrank.db")
        qty = conn.execute("SELECT quantity FROM inventory WHERE store_id=2 AND product_id=?", (top,)).fetchone()
        assert qty is not None and qty[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM inventory_events WHERE idempotency_key=?", (f"oos-{top}",)).fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM search_sessions WHERE policy LIKE 'online:%'").fetchone()[0] >= 2
    run(go())


def test_rate_limit_and_metrics_and_health(artifacts, creds):
    async def go():
        async with ASGIClient(_app(artifacts, rate_per_s=0.001, rate_burst=3)) as c:
            h = await _token(c, "shopper", creds["shopper"])
            codes = [(await c.get("/v1/search", params={"q": "chips", "store_id": 0}, headers=h)).status_code
                     for _ in range(5)]
            assert codes[:3] == [200, 200, 200] and codes[3] == 429
            m = (await c.get("/metrics")).text
            assert 'http_requests_total{route="/v1/search",status="429"}' in m
            assert "search_stage_ms_bucket" in m
            assert (await c.get("/healthz")).json() == {"status": "ok"}
            ready = await c.get("/readyz")
            assert ready.status_code == 200 and ready.json()["checks"]["redis"] == "disabled"
    run(go())


def test_latency_budget_degrades_gracefully(artifacts, creds):
    async def go():
        async with ASGIClient(_app(artifacts, latency_budget_ms=0.0001)) as c:
            h = await _token(c, "shopper", creds["shopper"])
            r = await c.get("/v1/search", params={"q": "paneer", "store_id": 1}, headers=h)
            assert r.status_code == 200
            body = r.json()
            assert body["degraded"] in ("ranking_skipped_budget", "timeout")
            assert len(body["results"]) > 0 and all(x["in_stock"] for x in body["results"])
    run(go())


def test_substitutes_endpoint(artifacts, creds):
    async def go():
        async with ASGIClient(_app(artifacts)) as c:
            h = await _token(c, "shopper", creds["shopper"])
            r = await c.get("/v1/products/0/substitutes", params={"store_id": 0}, headers=h)
            body = r.json()
            assert r.status_code == 200 and body["substitutes"]
            t0 = body["product"]["title"].split()[-3]
            assert all(s["in_stock"] for s in body["substitutes"])
            assert (await c.get("/v1/products/999999/substitutes", params={"store_id": 0}, headers=h)).status_code == 404
    run(go())
