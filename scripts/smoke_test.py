"""End-to-end smoke test against a running QuickRank deployment (local container or the public URL).

Usage: python scripts/smoke_test.py BASE_URL [--expect-catalog] [--min-catalog N] [--wait S]

Checks, in order: liveness and readiness; the demo token flow; dark-store search with query rewriting
("doodh 1 litre" -> "milk") and in-stock results only; stock-aware ranking (a product set out of stock in
the sandboxed demo store disappears from results, is listed under unavailable_matches with in-stock
substitutes, and comes back after a reset); the Amazon ESCI catalog search when expected; the demo UI;
and the Prometheus metrics. Exits non-zero on the first failure. Uses only the standard library.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def call(base, path, method="GET", body=None, token=None, params=None, timeout=60):
    url = base.rstrip("/") + path + ("?" + urllib.parse.urlencode(params) if params else "")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("user-agent", "quickrank-smoke-test")
    if data is not None:
        req.add_header("content-type", "application/json")
    if token:
        req.add_header("authorization", f"Bearer {token}")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, status = r.read(), r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read(), e.code
    ms = (time.perf_counter() - t0) * 1e3
    try:
        out = json.loads(raw)
    except ValueError:
        out = raw.decode(errors="replace")
    return status, out, ms


def check(cond, msg):
    if not cond:
        print(f"FAIL: {msg}")
        sys.exit(1)
    print(f"ok    {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--expect-catalog", action="store_true", help="require the Amazon ESCI catalog engine")
    ap.add_argument("--min-catalog", type=int, default=1, help="minimum catalog size when --expect-catalog")
    ap.add_argument("--wait", type=int, default=0, help="seconds to wait for /readyz (covers cold starts)")
    a = ap.parse_args()
    b = a.base
    report = {"base": b}

    deadline = time.time() + a.wait
    while True:
        try:
            status, ready, ms = call(b, "/readyz", timeout=30)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            status, ready, ms = 0, str(e), 0
        if status == 200 or time.time() > deadline:
            break
        time.sleep(10)
    check(status == 200 and ready.get("ready"), f"/readyz ready: {ready}")
    check(call(b, "/healthz")[1] == {"status": "ok"}, "/healthz ok")

    _, meta, _ = call(b, "/v1/meta")
    demo = meta["demo_store"]
    report.update(model=meta["model"], catalog_enabled=meta["catalog_enabled"], catalog_size=meta["catalog_size"],
                  stores=len(meta["stores"]))
    check(meta["personas"] and demo is not None, f"/v1/meta: model={meta['model']}, {len(meta['stores'])} stores")

    status, tok, _ = call(b, "/v1/demo/token", "POST", {"persona": "regular"})
    check(status == 200 and tok.get("access_token"), "demo token issued")
    t = tok["access_token"]

    status, r, ms = call(b, "/v1/search", token=t, params={"q": "doodh 1 litre", "store_id": demo})
    check(status == 200, f"dark-store search HTTP {status}")
    check(r["query_understanding"]["rewritten"] == "milk", f"query rewritten to {r['query_understanding']['rewritten']!r}")
    check(len(r["results"]) > 0 and all(x["in_stock"] for x in r["results"]),
          f"{len(r['results'])} results, all in stock (ranker {r['ranker']})")
    report["darkstore_search_ms_client"] = round(ms, 1)

    q = {"q": "milk", "store_id": demo}
    top = call(b, "/v1/search", token=t, params=q)[1]["results"][0]["product_id"]
    status, _, _ = call(b, "/v1/inventory/events", "POST",
                        {"events": [{"store_id": demo, "product_id": top, "quantity": 0}]}, token=t)
    check(status == 202, f"set product {top} out of stock in demo store {demo}")
    r = call(b, "/v1/search", token=t, params=q)[1]
    check(top not in [x["product_id"] for x in r["results"]], "out-of-stock product left the results")
    um = [u for u in r.get("unavailable_matches", []) if u["product_id"] == top]
    check(um and um[0]["substitutes"] and all(s["in_stock"] for s in um[0]["substitutes"]),
          f"listed as unavailable with {len(um[0]['substitutes']) if um else 0} in-stock substitutes")
    check(call(b, "/v1/demo/reset", "POST", token=t)[0] == 200, "demo store reset")
    r = call(b, "/v1/search", token=t, params=q)[1]
    check(top in [x["product_id"] for x in r["results"]], "product back after reset")

    status, cat, ms = call(b, "/v1/catalog/search", token=t, params={"q": "wireless earbuds for running", "k": 10})
    if a.expect_catalog:
        check(meta["catalog_enabled"] and meta["catalog_size"] >= a.min_catalog,
              f"catalog engine loaded with {meta['catalog_size']:,} products")
        check(status == 200 and len(cat["results"]) == 10, f"catalog search HTTP {status}, "
              f"{len(cat['results']) if status == 200 else 0} results, model {cat.get('model') if status == 200 else '-'}")
        check(all(h["title"] for h in cat["results"]), "catalog hits have titles")
        print("      top hits:", [h["title"][:60] for h in cat["results"][:3]])
        report.update(catalog_search_ms_client=round(ms, 1), catalog_timings_ms=cat["timings_ms"],
                      catalog_candidates=cat["n_candidates"])
    else:
        print(f"skip  catalog search (HTTP {status}; catalog_enabled={meta['catalog_enabled']})")

    status, html, _ = call(b, "/")
    check(status == 200 and "QuickRank" in html, "demo UI served")
    status, m, _ = call(b, "/metrics")
    check(status == 200 and "http_requests_total" in m and "search_stage_ms_bucket" in m, "Prometheus metrics")
    if a.expect_catalog:
        check('engine="catalog"' in m, "catalog stage latencies recorded in metrics")
    print("REPORT " + json.dumps(report))


if __name__ == "__main__":
    main()
