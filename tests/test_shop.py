"""Storefront back end (quickrank/storefront/shop.py) on artifacts from the quick pipeline: search, stock, cart and events."""
import numpy as np
import pytest

from quickrank.artifacts import load_bundle
from quickrank.serving.app import _personas
from quickrank.storage import db
from quickrank.storefront.shop import FREE_DELIVERY_FROM, Session, Shop


@pytest.fixture(scope="module")
def shop(artifacts):
    b = load_bundle(str(artifacts))
    conn = db.connect(str(artifacts / "quickrank.db"))
    qty, _ = db.read_inventory(conn, b.n_stores, len(b.products))
    rows = list(conn.execute("SELECT store_id, name, city FROM stores ORDER BY store_id"))
    conn.close()
    return Shop(b, qty.copy(), {int(i): f"{n}, {c}" for i, n, c in rows}, _personas(b))


def in_stock_pid(shop, store=0, min_qty=5):
    return int(np.flatnonzero(shop.qty[store] >= min_qty)[0])


def oos_pid(shop, store=0):
    return int(np.flatnonzero(shop.qty[store] == 0)[0])


def test_home_sections_only_show_in_stock_items(shop):
    s = Session()
    v = shop.home(s)
    assert v["page"] == "home" and len(v["sections"]) >= 3
    for sec in v["sections"]:
        assert all(p["in_stock"] for p in sec["products"]), sec["id"]
    assert sum(v["category_counts"].values()) == int((shop.qty[0] > 0).sum())


def test_search_understands_query_and_keeps_grid_in_stock(shop):
    s = Session()
    title = shop.title[in_stock_pid(shop)]
    v = shop.search(s, title.lower())
    assert v["products"], "no results for an exact title"
    assert all(p["in_stock"] for p in v["products"])
    assert v["interpretation"]["query"] == title.lower()
    assert s.recent[0] == title.lower()
    assert v["amazon"] is None                          # no catalogue engine in this fixture
    for u in v["unavailable"]:
        assert not u["product"]["in_stock"] and all(x["in_stock"] for x in u["substitutes"])


def test_search_filters_and_sorts(shop):
    s = Session()
    v = shop.search(s, "milk", sort="price_asc", filters={"veg": True})
    prices = [p["price"] for p in v["products"]]
    assert prices == sorted(prices)
    assert all(p["veg"] for p in v["products"])
    capped = shop.search(s, "milk", filters={"max_price": 30})
    assert all(p["price"] <= 30 for p in capped["products"])


def test_empty_query(shop):
    v = shop.search(Session(), "   ")
    assert v["query"] == "" and v["products"] == []


def test_cart_respects_stock_and_totals(shop):
    s = Session()
    pid = in_stock_pid(shop)
    shop.set_qty(s, pid, 2)
    cv = shop.cart_view(s)
    assert cv["count"] == 2 and cv["subtotal"] == pytest.approx(2 * shop.price[pid])
    expected_fee = 0.0 if cv["subtotal"] >= FREE_DELIVERY_FROM else 25.0
    assert cv["delivery_fee"] == expected_fee and cv["total"] == pytest.approx(cv["subtotal"] + expected_fee)
    shop.set_qty(s, pid, 999)                           # clamped to stock and to the per-item limit
    assert s.cart[pid] == min(20, int(shop.qty[0, pid]))
    shop.set_qty(s, pid, 0)
    assert pid not in s.cart
    with pytest.raises(ValueError, match="out of stock"):
        shop.set_qty(s, oos_pid(shop), 1)


def test_store_switch_flags_unavailable_items_and_swap_works(shop):
    s = Session()
    a = np.flatnonzero((shop.qty[0] > 3) & (shop.qty[1] == 0))
    if not len(a):
        pytest.skip("no item in stock at store 0 but not at store 1 in this fixture")
    pid = int(a[0])
    shop.set_qty(s, pid, 1)
    msg = shop.handle(s, {"type": "set_store", "store": 1})
    assert "not available here" in msg
    cv = shop.cart_view(s)
    assert cv["unavailable"] == 1 and cv["count"] == 0
    item = next(i for i in cv["items"] if i["id"] == pid)
    if item["swap"]:
        shop.handle(s, {"type": "swap", "pid": pid})
        assert pid not in s.cart and s.cart.get(item["swap"]["id"]) == 1


def test_demo_order_keeps_nothing_shipped_in_the_cart(shop):
    s = Session()
    with pytest.raises(ValueError):
        shop.place_demo_order(s)
    pid = in_stock_pid(shop)
    shop.set_qty(s, pid, 1)
    shop.handle(s, {"type": "place_order"})
    assert s.route == {"page": "order", "id": s.order["id"], "just_placed": True}
    assert s.order["id"].startswith("QR-DEMO-")
    assert s.cart == {} and shop.page(s)["order"]["total"] == s.order["total"]


def test_events_route_and_validate(shop):
    s = Session()
    shop.handle(s, {"type": "nav", "page": "category", "key": shop.cat[0]})
    v = shop.page(s)
    assert v["page"] == "category" and v["total"] > 0
    shop.handle(s, {"type": "refine", "sort": "price_desc", "filters": {"in_stock": True, "bogus": 1}})
    assert s.route["filters"] == {"in_stock": True}
    v = shop.page(s)
    assert all(p["in_stock"] for p in v["products"])
    prices = [p["price"] for p in v["products"]]
    assert prices == sorted(prices, reverse=True)
    shop.handle(s, {"type": "nav", "page": "product", "id": oos_pid(shop)})
    pv = shop.page(s)
    assert not pv["product"]["in_stock"] and all(x["in_stock"] for x in pv["substitutes"])
    shop.handle(s, {"type": "search", "q": "rice", "live": True})
    before = list(s.recent)
    shop.page(s)
    assert s.recent == before                           # as-you-type searches don't go into history
    assert shop.handle(s, {"type": "set_persona", "persona": "new"}).startswith("Now shopping as")
    for bad in ({"type": "set_store", "store": 999}, {"type": "set_persona", "persona": "admin"},
                {"type": "nav", "page": "category", "key": "nope"}, {"type": "nav", "page": "product", "id": 10**9}):
        with pytest.raises(ValueError):
            shop.handle(s, bad)


def test_vocab_is_real_catalogue_text(shop):
    v = shop.vocab()
    assert set(v["titles"]) <= set(shop.title) and len(v["categories"]) == len(set(shop.cat))


def test_every_product_type_has_its_own_illustration(shop):
    import re
    from pathlib import Path
    js = (Path(__file__).resolve().parents[1] / "demo" / "storefront" / "icons.js").read_text()
    body = js[js.index("const TYPE_ART = {"):js.index("};", js.index("const TYPE_ART = {"))]
    keys = set(re.findall(r"^\s{2}(\w+):", body, re.M))
    assert set(shop.type_key) <= keys, set(shop.type_key) - keys
    assert shop.card(0, 0)["type_key"] == shop.type_key[0]


def test_mispriced_simulator_items_are_never_shown(shop):
    """A catalogue from the fixed simulator hides nothing; one with the artifacts-v2 bug hides exactly the
    mis-priced packs (apple 1 kg priced by grams-per-piece), never the correct ones."""
    from quickrank.storefront.shop import mispriced
    assert not shop.hidden.any()
    broken = shop.p.copy()
    big_apples = (broken.type_key == "apple") & (broken.size_unit == "g")
    assert big_apples.any()
    broken.loc[big_apples, "price"] *= 150          # what the old size ratio (1000 g / 4 pc) did
    hidden = mispriced(broken)
    assert (hidden == big_apples.to_numpy()).all()


def test_price_sort_stays_within_the_query_type(shop):
    s = Session()
    rel = shop.search(s, "onion")
    v = shop.search(s, "onion", sort="price_desc")
    if v["sort_scope"] is None:
        pytest.skip("results in this fixture don't agree on one type")
    assert v["sort_scope"]["type"] == "Onion" and all(p["type"] == "Onion" for p in v["products"])
    assert len(v["products"]) + v["sort_scope"]["left_out"] == len(rel["products"])
    assert rel["sort_scope"] is None


def test_vegetarian_home_has_no_non_veg_shelves_or_products(shop):
    s = Session(persona="vegetarian")
    home = shop.home(s)
    cards = [p for sec in home["sections"] for p in sec["products"]]
    assert cards and all(shop.veg[p["id"]] for p in cards)
    meat = [c for c in home["category_counts"] if all(not shop.veg[i] for i in np.flatnonzero(shop.cat == c))]
    assert meat and not any(sec.get("category") in meat for sec in home["sections"])   # e.g. meat_eggs: no shelf
    regular = shop.home(Session(persona="regular"))
    assert any(not shop.veg[p["id"]] for sec in regular["sections"] for p in sec["products"])


def test_amazon_results_are_cached_per_query(shop):
    class Stub:
        size, calls = 10, 0

        def search(self, q, k):
            Stub.calls += 1
            return {"n_candidates": 1, "timings_ms": {"total": 1.0}, "model": "stub",
                    "results": [{"title": q, "brand": "", "color": "", "product_id": "A1", "score": 1.0,
                                 "retrieved_by": ["bm25"]}]}
    old, shop.catalog = shop.catalog, Stub()
    try:
        a = shop.amazon("Milk")
        b = shop.amazon("milk")
        assert a is b and Stub.calls == 1
        for i in range(300):
            shop.amazon(f"q{i}")
        assert len(shop._amazon_cache) == 256 and Stub.calls == 301
    finally:
        shop.catalog = old
        shop._amazon_cache.clear()


def test_search_says_when_no_query_word_matches(shop):
    s = Session()
    assert shop.search(s, "milk", amazon=False)["interpretation"]["keyword_match"] is True
    v = shop.search(s, "xyzzqq", amazon=False)
    assert v["interpretation"]["keyword_match"] is False     # results are dense-only nearest items
    assert shop.search(s, "1kg", amazon=False)["interpretation"]["keyword_match"] is True   # size only: no words
