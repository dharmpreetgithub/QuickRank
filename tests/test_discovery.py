"""Discovery features of the demo storefront: collections, pack sizes, price bands, type counts, filter checks."""
import numpy as np
import pytest

from quickrank.artifacts import load_bundle
from quickrank.serving.app import _personas
from quickrank.storage import db
from quickrank.storefront.shop import COLLECTIONS, Session, Shop, clean_filters


@pytest.fixture(scope="module")
def shop(artifacts):
    b = load_bundle(str(artifacts))
    conn = db.connect(str(artifacts / "quickrank.db"))
    qty, _ = db.read_inventory(conn, b.n_stores, len(b.products))
    rows = list(conn.execute("SELECT store_id, name, city FROM stores ORDER BY store_id"))
    conn.close()
    return Shop(b, qty.copy(), {int(i): f"{n}, {c}" for i, n, c in rows}, _personas(b))


def test_collections_show_only_their_types_in_stock(shop):
    s = Session()
    for key, (_, _, types) in COLLECTIONS.items():
        shop.handle(s, {"type": "nav", "page": "collection", "key": key})
        v = shop.page(s)
        assert v["page"] == "collection" and v["title"]
        assert all(p["in_stock"] and p["type_key"] in types for p in v["products"]), key
        assert sum(v["type_counts"].values()) == v["total"] == len(v["products"])
    with pytest.raises(ValueError):
        shop.handle(s, {"type": "nav", "page": "collection", "key": "nope"})


def test_collection_refines_like_a_category(shop):
    s = Session()
    shop.handle(s, {"type": "nav", "page": "collection", "key": "breakfast"})
    shop.handle(s, {"type": "refine", "sort": "price_asc", "filters": {"type": "Milk", "veg": True}})
    v = shop.page(s)
    prices = [p["price"] for p in v["products"]]
    assert v["products"] and prices == sorted(prices) and all(p["type"] == "Milk" and p["veg"] for p in v["products"])


def test_price_bands(shop):
    s = Session()
    v = shop.search(s, "milk", filters={"min_price": 50, "max_price": 100})
    assert v["products"] and all(50 <= p["price"] <= 100 for p in v["products"])
    v = shop.search(s, "milk", filters={"min_price": 100})
    assert all(p["price"] >= 100 for p in v["products"])


def test_filters_from_the_browser_are_checked():
    assert clean_filters({"veg": "yes", "min_price": "50", "max_price": 100, "brand": "x" * 500, "evil": 1,
                          "type": ["a"], "in_stock": 0}) == {"veg": True, "max_price": 100.0, "brand": "x" * 80}
    assert clean_filters(None) == {} and clean_filters({"max_price": True, "min_price": -5}) == {}


def test_pack_sizes_are_the_same_product_in_other_sizes(shop):
    s = Session()
    multi = [k for k, ids in shop._pack.items() if len([i for i in ids if not shop.hidden[i]]) >= 2]
    assert multi
    pid = shop._pack[multi[0]][0]
    v = shop.product(s, pid)
    sizes = v["sizes"]
    assert len(sizes) >= 2 and sum(x["current"] for x in sizes) == 1
    assert len({(shop.brand[x["id"]], shop.type_id[x["id"]], shop.p.variant.iloc[x["id"]]) for x in sizes}) == 1
    bases = [shop.size_base[x["id"]] for x in sizes]
    assert bases == sorted(bases)
    single = next(i for i, k in enumerate(shop._pack_key) if len(shop._pack[k]) == 1 and not shop.hidden[i])
    assert shop.product(s, single)["sizes"] == []


def test_category_type_counts_match_stock(shop):
    s = Session()
    v = shop.category(s, shop.cat[0])
    stock = shop.in_stock(0, s)
    for t, n in v["type_counts"].items():
        assert n == int(((shop.type == t) & (shop.cat == shop.cat[0]) & stock & ~shop.hidden).sum())


def test_vocab_lists_collections(shop):
    v = shop.vocab()
    assert [c["key"] for c in v["collections"]] == list(COLLECTIONS) and v["popular"] == []
    assert np.all([isinstance(c["title"], str) for c in v["collections"]])
