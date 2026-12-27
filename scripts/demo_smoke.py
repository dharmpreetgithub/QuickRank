"""Smoke-test the Streamlit storefront on the real release, the way a visitor would use it.

Usage: QR_DEMO_DATA=/path python scripts/demo_smoke.py [--catalog-queries 200] [--data data/esci]

1. Runs the real demo/streamlit_app.py with streamlit.testing AppTest: first start (downloads and verifies
   the release if QR_DEMO_DATA is empty) and renders the storefront without an exception.
2. Plays a visitor's session through the same event handler the page uses (quickrank/storefront/shop.py Shop.handle, the
   code each UI click reaches): typo + Hinglish search, filters, cart, store switch with substitutes,
   demo checkout, plus Amazon catalogue searches (ESCI test queries when --data is given).
The UI itself is tested in a real browser by scripts/storefront_e2e.py.
Prints one JSON line per phase and exits non-zero on any failure or app exception.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(ROOT / "demo" / "streamlit_app.py")


def say(**kw):
    print(json.dumps(kw), flush=True)


def fail(msg):
    say(phase="FAIL", error=msg)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog-queries", type=int, default=200)
    ap.add_argument("--data")
    a = ap.parse_args()
    t0 = time.time()
    at = AppTest.from_file(APP, default_timeout=3600).run()
    if at.exception:
        fail(str([e.value for e in at.exception]))
    if at.error:
        fail(str([e.value for e in at.error]))
    say(phase="first_start", seconds=round(time.time() - t0, 1))

    from quickrank.serving.catalog_lite import LiteCatalogEngine
    from quickrank.storefront.shop import Session, load_shop
    data = Path(os.getenv("QR_DEMO_DATA", Path.home() / ".cache" / "quickrank" / "artifacts-v2"))
    shop = load_shop(data, LiteCatalogEngine(str(data / "catalog")))
    s = Session()
    home = shop.page(s)
    if len(home["sections"]) < 5 or not all(p["in_stock"] for sec in home["sections"] for p in sec["products"]):
        fail("home page sections missing or showing out-of-stock items")

    # typo + size, Hinglish
    shop.handle(s, {"type": "search", "q": "amul buter 500g"})
    v = shop.page(s)
    i = v["interpretation"]
    if i["corrections"].get("buter") != "butter" or i["size"] != "500 g" or not v["products"]:
        fail(f"query understanding failed: {i}")
    if not all(p["in_stock"] for p in v["products"]) or not v["amazon"]["results"]:
        fail("search grid not stock-aware, or no Amazon section")
    shop.handle(s, {"type": "search", "q": "doodh 1 litre"})
    v = shop.page(s)
    if "milk" not in v["interpretation"]["rewritten"]:
        fail(f"Hinglish rewrite failed: {v['interpretation']}")
    say(phase="search", typo=i["corrections"], size=i["size"], hinglish=v["interpretation"]["rewritten"],
        top=v["products"][0]["title"], engine_ms=v["engine"]["ms"], amazon_ms=v["amazon"]["ms"])

    shop.handle(s, {"type": "refine", "sort": "price_asc", "filters": {"veg": True}})
    prices = [p["price"] for p in shop.page(s)["products"]]
    if prices != sorted(prices):
        fail("sort by price failed")

    # cart, store switch, substitutes, demo order
    pid = v["products"][0]["id"]
    shop.handle(s, {"type": "cart_set", "pid": pid, "qty": 2})
    other = next((st for st in shop.stores if shop.qty[st, pid] == 0), None)
    swapped = None
    if other is not None:
        msg = shop.handle(s, {"type": "set_store", "store": other})
        cv = shop.cart_view(s)
        if cv["unavailable"] != 1 or "not available" not in msg:
            fail("store switch did not flag the unavailable cart item")
        if cv["items"][0]["swap"]:
            swapped = cv["items"][0]["swap"]["title"]
            shop.handle(s, {"type": "swap", "pid": pid})
    cv = shop.cart_view(s)
    if cv["count"] == 0:
        shop.handle(s, {"type": "cart_set", "pid": int(shop.in_stock(s.store).nonzero()[0][0]), "qty": 1})
    shop.handle(s, {"type": "place_order"})
    if not s.order["id"].startswith("QR-DEMO-") or shop.cart_view(s)["count"]:
        fail("demo order failed")
    say(phase="cart", store_switch=other is not None, swapped_for=swapped, order_total=s.order["total"])

    # Amazon catalogue latency
    queries = ["usb c cable 6 ft", "running shoes women", "iphone 12 case", "dog food grain free"]
    if a.data:
        import pandas as pd
        t1 = pd.read_parquet(Path(a.data) / "task1.parquet", columns=["query", "subset"])
        queries = t1[t1.subset == "test"]["query"].drop_duplicates().sample(a.catalog_queries, random_state=3).tolist()
    lat = []
    for q in queries[:a.catalog_queries]:
        t = time.perf_counter()
        r = shop.amazon(q)
        lat.append((time.perf_counter() - t) * 1e3)
        if not r["results"]:
            fail(f"no catalogue results for {q!r}")
    lat.sort()
    say(phase="catalog", queries=len(lat), ms_p50=round(lat[len(lat) // 2], 1), ms_p95=round(lat[int(len(lat) * .95)], 1))

    if not shop.metrics.get("esci_lgbm"):
        fail("metrics for the 'How it works' page missing")
    if "torch" in sys.modules:
        fail("the demo imported PyTorch; it must run without it")
    say(phase="done", seconds=round(time.time() - t0, 1), torch_imported=False)


if __name__ == "__main__":
    main()
