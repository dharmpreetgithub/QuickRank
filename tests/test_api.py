"""End-to-end API tests (FastAPI TestClient) against artifacts from a small (--quick) pipeline run."""
import time

import pytest
from fastapi.testclient import TestClient

from quickrank.serving.app import Settings, create_app
from quickrank.serving.auth import create_client
from quickrank.storage import db

SECRET = "t" * 48


@pytest.fixture(scope="session")
def creds(artifacts):
    conn = db.connect(artifacts / "quickrank.db")
    s1 = create_client(conn, "shopper", ["search:read"], user_id=7)
    s2 = create_client(conn, "wms", ["inventory:write"])
    conn.close()
    return {"shopper": s1, "wms": s2}


def client(artifacts, **kw):
    return TestClient(create_app(Settings(artifacts_dir=str(artifacts), jwt_secret=SECRET, redis_url=None,
                                          catalog_dir=None, **kw)))


def tok(c, cid, secret):
    r = c.post("/v1/auth/token", json={"client_id": cid, "client_secret": secret})
    assert r.status_code == 200, r.text
    return {"authorization": f"Bearer {r.json()['access_token']}"}


def test_auth_required_and_scoped(artifacts, creds):
    with client(artifacts) as c:
        assert c.get("/v1/search", params={"q": "milk", "store_id": 0}).status_code == 401
        assert c.post("/v1/auth/token", json={"client_id": "shopper", "client_secret": "nope"}).status_code == 401
        h_wms = tok(c, "wms", creds["wms"])
        assert c.get("/v1/search", params={"q": "milk", "store_id": 0}, headers=h_wms).status_code == 403
        r = c.get("/v1/search", params={"q": "milk", "store_id": 0}, headers={"authorization": "Bearer abc.def.ghi"})
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"


def test_search_returns_in_stock_relevant_results(artifacts, creds):
    with client(artifacts) as c:
        h = tok(c, "shopper", creds["shopper"])
        r = c.get("/v1/search", params={"q": "doodh 1 litre", "store_id": 3, "debug": "true"}, headers=h)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["query_understanding"]["rewritten"] == "milk"
        assert body["query_understanding"]["size"] == {"value": 1000.0, "unit": "ml"}
        res = body["results"]
        assert len(res) == 20 and all(x["in_stock"] for x in res)
        assert sum("Milk" in x["title"] for x in res[:5]) == 5
        assert any(x["size"] == "1 l" for x in res[:5])
        assert body["timings_ms"]["total"] > 0 and r.headers["x-request-id"]
        r2 = c.get("/v1/search", params={"q": "mlik", "store_id": 3}, headers=h)
        assert r2.json()["query_understanding"]["corrections"] == {"mlik": "milk"}
        r3 = c.get("/v1/search", params={"q": "Doodh 1L", "store_id": 5}, headers=h)
        assert r3.json()["cache_hit"] is True
        base = c.get("/v1/search", params={"q": "milk", "store_id": 3, "ranker": "hybrid"}, headers=h)
        assert base.status_code == 200 and base.json()["ranker"] == "hybrid"
        assert c.get("/v1/search", params={"q": "", "store_id": 0}, headers=h).status_code == 422
        assert c.get("/v1/search", params={"q": "milk", "store_id": 9999}, headers=h).status_code == 404


def test_inventory_event_takes_effect_on_next_search(artifacts, creds):
    with client(artifacts) as c:
        hs = tok(c, "shopper", creds["shopper"])
        hw = tok(c, "wms", creds["wms"])
        q = {"q": "bread", "store_id": 2}
        top = c.get("/v1/search", params=q, headers=hs).json()["results"][0]["product_id"]
        ev = {"events": [{"store_id": 2, "product_id": top, "quantity": 0, "idempotency_key": f"oos-{top}"}]}
        r = c.post("/v1/inventory/events", json=ev, headers=hw)
        assert r.status_code == 202 and r.json() == {"applied": 1, "duplicates": 0}
        assert c.post("/v1/inventory/events", json=ev, headers=hw).json() == {"applied": 0, "duplicates": 1}
        body = c.get("/v1/search", params=q, headers=hs).json()
        assert top not in [x["product_id"] for x in body["results"]]
        um = body.get("unavailable_matches", [])
        assert any(u["product_id"] == top and u["substitutes"] for u in um)
        assert all(s["in_stock"] for u in um for s in u["substitutes"])
        time.sleep(0.4)        # let the write-behind flush
    conn = db.connect(artifacts / "quickrank.db")
    assert conn.execute("SELECT quantity FROM inventory WHERE store_id=2 AND product_id=?", (top,)).fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM inventory_events WHERE idempotency_key=?", (f"oos-{top}",)).fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM search_sessions WHERE policy LIKE 'online:%'").fetchone()[0] >= 2


def test_demo_token_is_sandboxed(artifacts):
    with client(artifacts) as c:
        meta = c.get("/v1/meta").json()
        assert set(meta["personas"]) == {"regular", "vegetarian", "new"} and "user_id" not in meta["personas"]["regular"]
        h = {"authorization": "Bearer " + c.post("/v1/demo/token", json={"persona": "vegetarian"}).json()["access_token"]}
        assert c.get("/v1/search", params={"q": "eggs", "store_id": 0}, headers=h).status_code == 200
        demo = meta["demo_store"]
        r = c.post("/v1/inventory/events", headers=h,
                   json={"events": [{"store_id": demo + 1, "product_id": 0, "quantity": 0}]})
        assert r.status_code == 403                                   # other stores are off limits
        pid = c.get("/v1/search", params={"q": "milk", "store_id": demo}, headers=h).json()["results"][0]["product_id"]
        assert c.post("/v1/inventory/events", headers=h,
                      json={"events": [{"store_id": demo, "product_id": pid, "quantity": 0}]}).status_code == 202
        ids = [x["product_id"] for x in c.get("/v1/search", params={"q": "milk", "store_id": demo}, headers=h).json()["results"]]
        assert pid not in ids
        assert c.post("/v1/demo/reset", headers=h).status_code == 200
        ids = [x["product_id"] for x in c.get("/v1/search", params={"q": "milk", "store_id": demo}, headers=h).json()["results"]]
        assert pid in ids
    conn = db.connect(artifacts / "quickrank.db")    # demo edits are never persisted
    assert conn.execute("SELECT COUNT(*) FROM inventory_events WHERE store_id=?", (demo,)).fetchone()[0] == 0


def test_rate_limit_metrics_health_docs(artifacts, creds):
    with client(artifacts, rate_per_s=0.001, rate_burst=3) as c:
        h = tok(c, "shopper", creds["shopper"])
        codes = [c.get("/v1/search", params={"q": "chips", "store_id": 0}, headers=h).status_code for _ in range(5)]
        assert codes[:3] == [200, 200, 200] and codes[3] == 429
        m = c.get("/metrics").text
        assert 'http_requests_total{route="/v1/search",status="429"}' in m
        assert "search_stage_ms_bucket" in m
        assert c.get("/healthz").json() == {"status": "ok"}
        ready = c.get("/readyz")
        assert ready.status_code == 200 and ready.json()["checks"]["redis"] == "disabled"
        spec = c.get("/openapi.json").json()
        assert "/v1/search" in spec["paths"] and "/v1/inventory/events" in spec["paths"]
        assert c.get("/").status_code == 200 and "QuickRank" in c.get("/").text
        assert c.get("/v1/catalog/search", params={"q": "x"}, headers=h).status_code in (404, 429)


def test_latency_budget_degrades_gracefully(artifacts, creds):
    with client(artifacts, latency_budget_ms=0.0001) as c:
        h = tok(c, "shopper", creds["shopper"])
        body = c.get("/v1/search", params={"q": "paneer", "store_id": 1}, headers=h).json()
        assert body["degraded"] in ("ranking_skipped_budget", "timeout")
        assert len(body["results"]) > 0 and all(x["in_stock"] for x in body["results"])


def test_substitutes_endpoint(artifacts, creds):
    with client(artifacts) as c:
        h = tok(c, "shopper", creds["shopper"])
        body = c.get("/v1/products/0/substitutes", params={"store_id": 0}, headers=h).json()
        assert body["substitutes"] and all(s["in_stock"] for s in body["substitutes"])
        assert c.get("/v1/products/999999/substitutes", params={"store_id": 0}, headers=h).status_code == 404


def test_security_headers_and_error_shape(artifacts):
    with client(artifacts) as c:
        r = c.get("/")
        csp = r.headers["content-security-policy"]
        assert "script-src 'self'" in csp and "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
        assert r.headers["x-content-type-options"] == "nosniff"
        assert "<script>" not in r.text and c.get("/static/app.js").status_code == 200
        h = {"authorization": "Bearer " + c.post("/v1/demo/token", json={"persona": "new"}).json()["access_token"]}
        bad = c.get("/v1/search", params={"q": "x" * 500, "store_id": 0}, headers=h)
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "invalid_request"
        assert c.post("/v1/demo/token", json={"persona": "admin"}).status_code == 422


def test_meta_finds_reports_in_sibling_esci_folder(artifacts):
    import json as _json
    esci = artifacts.parent / "esci"
    esci.mkdir(exist_ok=True)
    (esci / "ranking_report.json").write_text(_json.dumps({"test": {}, "data": {"queries": {"test": 1}}}))
    with client(artifacts) as c:
        reports = c.get("/v1/meta").json()["reports"]
        assert "esci_ranking" in reports


def test_assistant_conversation_over_http(artifacts, creds):
    with client(artifacts) as c:
        h = tok(c, "shopper", creds["shopper"])
        hw = tok(c, "wms", creds["wms"])
        assert c.post("/v1/assistant/conversations", json={"store_id": 4}).status_code == 401
        assert c.post("/v1/assistant/conversations", json={"store_id": 999}, headers=h).status_code == 404
        names = {t["name"] for t in c.get("/v1/assistant/tools", headers=h).json()["tools"]}
        assert {"search_products", "add_to_cart", "compare_products"} <= names
        conv = c.post("/v1/assistant/conversations", json={"store_id": 4}, headers=h)
        assert conv.status_code == 201, conv.text
        cid = conv.json()["conversation_id"]
        url = f"/v1/assistant/conversations/{cid}/messages"
        assert c.post(url, json={"text": ""}, headers=h).status_code == 422
        r = c.post(url, json={"text": "milk under 80"}, headers=h).json()
        assert r["products"] and all(p["in_stock"] and p["price"] <= 80 for p in r["products"])
        assert r["trace"][0]["tool"] == "search_products" and r["grounding"]["grounded"]
        first = r["products"][0]["id"]
        # stock events reach the assistant on the next message
        ev = {"events": [{"store_id": 4, "product_id": first, "quantity": 0, "idempotency_key": f"asst-{first}"}]}
        assert c.post("/v1/inventory/events", json=ev, headers=hw).status_code == 202
        again = c.post(url, json={"text": "milk under 80"}, headers=h).json()
        assert first not in [p["id"] for p in again["products"]]
        r = c.post(url, json={"text": "add the first one"}, headers=h).json()
        assert r["proposal"] and c.get(f"/v1/assistant/conversations/{cid}/cart", headers=h).json()["count"] == 0
        r = c.post(url, json={"text": "yes"}, headers=h).json()
        cart = c.get(f"/v1/assistant/conversations/{cid}/cart", headers=h).json()
        assert cart["count"] == 1 and cart["total"] >= cart["subtotal"] > 0
        # another client can't see or use this conversation
        c2 = tok(c, "wms", creds["wms"])
        assert c.post(url, json={"text": "hi"}, headers=c2).status_code == 403          # wrong scope
        other = create_client(db.connect(artifacts / "quickrank.db"), "shopper2", ["search:read"])
        h2 = tok(c, "shopper2", other)
        assert c.post(url, json={"text": "hi"}, headers=h2).status_code == 404
        assert "/v1/assistant/conversations/{cid}/messages" in c.get("/openapi.json").json()["paths"]


def test_assistant_yes_button_confirms_only_its_own_proposal(artifacts, creds):
    with client(artifacts) as c:
        h = tok(c, "shopper", creds["shopper"])
        cid = c.post("/v1/assistant/conversations", json={"store_id": 4}, headers=h).json()["conversation_id"]
        url = f"/v1/assistant/conversations/{cid}/messages"
        c.post(url, json={"text": "milk"}, headers=h)
        old = c.post(url, json={"text": "add the first one"}, headers=h).json()["proposal"]["confirmation"]
        new = c.post(url, json={"text": "add the second one"}, headers=h).json()["proposal"]["confirmation"]
        r = c.post(url, json={"text": "yes", "confirmation": old}, headers=h).json()
        assert "no longer active" in r["reply"]
        assert c.get(f"/v1/assistant/conversations/{cid}/cart", headers=h).json()["count"] == 0
        c.post(url, json={"text": "yes", "confirmation": new}, headers=h)
        assert c.get(f"/v1/assistant/conversations/{cid}/cart", headers=h).json()["count"] == 1
        assert c.post(url, json={"text": "yes", "confirmation": "not-a-token"}, headers=h).status_code == 422
