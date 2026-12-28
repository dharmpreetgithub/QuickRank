"""Commerce core of the demo storefront: stock taken by demo orders, order tracking and cancelling, simulated
coupons, wishlist, recently viewed, reorder, and the browser snapshot that survives a reload (untrusted input)."""
import json
import random

import numpy as np
import pytest

from quickrank.artifacts import load_bundle
from quickrank.assistant.tools import Toolbox, ToolError
from quickrank.serving.app import _personas
from quickrank.storage import db
from quickrank.storefront import offers
from quickrank.storefront.orders import slots, status
from quickrank.storefront.shop import DELIVERY_FEE, FREE_DELIVERY_FROM, MAX_VIEWED, Session, Shop

T0 = 1_767_000_000.0          # a fixed clock for the tests


@pytest.fixture(scope="module")
def _shop(artifacts):
    b = load_bundle(str(artifacts))
    conn = db.connect(str(artifacts / "quickrank.db"))
    qty, _ = db.read_inventory(conn, b.n_stores, len(b.products))
    rows = list(conn.execute("SELECT store_id, name, city FROM stores ORDER BY store_id"))
    conn.close()
    sh = Shop(b, qty.copy(), {int(i): f"{n}, {c}" for i, n, c in rows}, _personas(b))
    sh.clock = lambda: sh.now
    return sh


@pytest.fixture()
def shop(_shop):
    """The shop never changes state of its own (visitors' changes live in their Sessions); only the clock resets."""
    _shop.now = T0
    return _shop


def stocked(shop, n=1, store=0, min_qty=3, cat=None):
    m = (shop.qty[store] >= min_qty) & ~shop.hidden
    if cat:
        m &= shop.cat == cat
    ids = np.flatnonzero(m)
    assert len(ids) >= n, "fixture has too few stocked products"
    return [int(i) for i in ids[:n]]


def order_of(shop, s, items):
    for pid, q in items:
        shop.set_qty(s, pid, q)
    shop.handle(s, {"type": "place_order"})
    return s.order


# ---- stock -------------------------------------------------------------------------------------------------
def test_a_demo_order_takes_its_items_out_of_this_visitors_stock_only(shop):
    pid = stocked(shop)[0]
    base = int(shop.qty[0, pid])
    a, b = Session(), Session()
    order_of(shop, a, [(pid, 2)])
    assert shop.left(a, pid) == base - 2 and shop.card(pid, 0, 0, a)["left"] == base - 2
    assert shop.left(b, pid) == base                     # another visitor's store is untouched
    assert int(shop.qty[0, pid]) == base                  # and so is the shared stock array
    shop.set_qty(a, pid, 999)
    assert a.cart[pid] == min(20, base - 2)               # cannot buy what this visitor already took


def test_buying_the_last_units_makes_the_product_out_of_stock(shop):
    pid = int(np.flatnonzero((shop.qty[0] == 2) & ~shop.hidden)[0])
    s = Session()
    order_of(shop, s, [(pid, 2)])
    assert not shop.in_stock(0, s)[pid]
    with pytest.raises(ValueError, match="out of stock"):
        shop.set_qty(s, pid, 1)
    v = shop.handle(s, {"type": "nav", "page": "product", "id": pid}) or shop.page(s)
    assert not v["product"]["in_stock"] and all(x["in_stock"] for x in v["substitutes"])


def test_cancelling_puts_the_items_back(shop):
    pid = stocked(shop)[0]
    base = int(shop.qty[0, pid])
    s = Session()
    o = order_of(shop, s, [(pid, 3)])
    shop.handle(s, {"type": "cancel_order", "id": o["id"]})
    assert shop.left(s, pid) == base and o["cancelled_at"] == T0


def test_assistant_sees_the_same_stock_as_the_storefront(shop):
    pid = int(np.flatnonzero((shop.qty[0] == 1) & ~shop.hidden)[0])
    s = Session()
    order_of(shop, s, [(pid, 1)])
    tb = Toolbox(shop, s)
    with pytest.raises(ToolError, match="out of stock"):
        tb.call("propose_cart_change", {"changes": [{"product_id": pid, "qty": 1}]})


# ---- tracking ----------------------------------------------------------------------------------------------
def test_express_tracking_moves_with_the_clock_and_cancel_closes_at_dispatch(shop):
    s = Session()
    o = order_of(shop, s, [(stocked(shop)[0], 1)])
    assert o["slot"]["kind"] == "express"
    seen = []
    for minutes in (0, 3, 6, 11):
        shop.now = T0 + minutes * 60
        st = shop.page(s)["order"]["status"] if s.route["page"] == "order" else None
        seen.append((st["key"], st["can_cancel"]))
    assert seen == [("placed", True), ("packed", True), ("out", False), ("delivered", False)]
    with pytest.raises(ValueError, match="no longer be cancelled"):
        shop.handle(s, {"type": "cancel_order", "id": o["id"]})


def test_scheduled_slot_is_booked_validated_and_tracked(shop):
    s = Session()
    shop.set_qty(s, stocked(shop)[0], 1)
    v = shop.handle(s, {"type": "nav", "page": "checkout"}) or shop.page(s)
    sched = [x for x in v["slots"] if x["kind"] == "scheduled"]
    assert v["slots"][0]["id"] == "express" and len(sched) == 3
    assert all(x["start"] >= T0 + 3600 and x["start"] % 3600 == 0 for x in sched)
    with pytest.raises(ValueError, match="no longer available"):
        shop.handle(s, {"type": "set_slot", "slot": "s123"})
    shop.handle(s, {"type": "set_slot", "slot": sched[0]["id"]})
    shop.handle(s, {"type": "place_order"})
    o = s.order
    assert o["slot"]["start"] == sched[0]["start"]
    assert status(o, T0 + 60)["key"] == "placed" and status(o, T0 + 60)["can_cancel"]
    assert status(o, sched[0]["start"] + 20 * 60)["key"] == "delivered"


def test_a_slot_that_has_passed_is_refused_at_order_time(shop):
    s = Session()
    shop.set_qty(s, stocked(shop)[0], 1)
    sid = slots(T0, 10)[1]["id"]
    shop.handle(s, {"type": "set_slot", "slot": sid})
    shop.now = T0 + 5 * 3600
    with pytest.raises(ValueError, match="slot has passed"):
        shop.handle(s, {"type": "place_order"})
    assert s.slot == "express" and s.cart and not s.orders


def test_order_history_keeps_the_newest_ten(shop):
    s = Session()
    pid = int(np.flatnonzero((shop.qty[0] >= 15) & ~shop.hidden)[0])
    for _ in range(12):
        order_of(shop, s, [(pid, 1)])
    v = shop.handle(s, {"type": "nav", "page": "orders"}) or shop.page(s)
    assert len(v["orders"]) == 10 and len({o["id"] for o in v["orders"]}) == 10
    with pytest.raises(ValueError, match="unknown order"):
        shop.handle(s, {"type": "nav", "page": "order", "id": "QR-DEMO-000000"})


# ---- offers ------------------------------------------------------------------------------------------------
def test_offer_rules():
    w, sv, fr = (offers.BY_CODE[c] for c in ("WELCOME50", "SAVE10", "FRESH15"))
    assert offers.evaluate(w, [("dairy", 300)], 0)["discount"] == 50
    assert offers.evaluate(w, [("dairy", 300)], 1)["eligible"] is False
    short = offers.evaluate(w, [("dairy", 200)], 0)
    assert not short["eligible"] and short["short"] == 49
    assert offers.evaluate(sv, [("dairy", 600)], 0)["discount"] == 60
    assert offers.evaluate(sv, [("dairy", 2000)], 0)["discount"] == 75          # capped
    assert offers.evaluate(fr, [("dairy", 900), ("fruits_vegetables", 100)], 0)["eligible"] is False
    assert offers.evaluate(fr, [("dairy", 900), ("fruits_vegetables", 200)], 0)["discount"] == 30
    assert offers.evaluate(fr, [("fruits_vegetables", 1000)], 0)["discount"] == 40


def test_bill_applies_the_coupon_exactly_and_orders_keep_it(shop):
    s = Session()
    for pid in stocked(shop, 30):
        shop.set_qty(s, pid, 1)
        if shop.cart_view(s)["subtotal"] >= 260:
            break
    msg = shop.handle(s, {"type": "set_coupon", "code": "welcome50"})
    cv = shop.cart_view(s)
    assert "applied" in msg and cv["discount"] == 50
    fee = 0.0 if cv["subtotal"] >= FREE_DELIVERY_FROM else DELIVERY_FEE
    assert cv["total"] == pytest.approx(cv["subtotal"] - 50 + fee)
    o = order_of(shop, s, [])
    assert o["discount"] == 50 and o["coupon"] == "WELCOME50" and o["total"] == cv["total"] and s.coupon is None
    for pid in stocked(shop, 30)[10:]:                  # second order: the welcome offer no longer applies
        shop.set_qty(s, pid, 1)
    shop.handle(s, {"type": "set_coupon", "code": "WELCOME50"})
    assert shop.cart_view(s)["discount"] == 0 and "first demo order" in shop.cart_view(s)["coupon"]["reason"]
    with pytest.raises(ValueError, match="no demo coupon"):
        shop.handle(s, {"type": "set_coupon", "code": "FREE100"})
    assert "removed" in shop.handle(s, {"type": "set_coupon", "code": None}) and s.coupon is None


# ---- wishlist, recently viewed, reorder -------------------------------------------------------------------
def test_wishlist_toggles_and_skips_hidden_products(shop):
    s = Session()
    a, b = stocked(shop, 2)
    assert "Saved" in shop.handle(s, {"type": "wish", "pid": a})
    shop.handle(s, {"type": "wish", "pid": b})
    assert s.wishlist == [b, a]
    assert "Removed" in shop.handle(s, {"type": "wish", "pid": a}) and s.wishlist == [b]
    shop.handle(s, {"type": "nav", "page": "wishlist"})
    assert [p["id"] for p in shop.page(s)["products"]] == [b]
    if shop.hidden.any():
        with pytest.raises(ValueError):
            shop.handle(s, {"type": "wish", "pid": int(np.flatnonzero(shop.hidden)[0])})
    for bad in ("x", None, -1, 10**9):
        with pytest.raises(ValueError):
            shop.handle(s, {"type": "wish", "pid": bad})


def test_recently_viewed_is_newest_first_deduplicated_and_capped(shop):
    s = Session()
    ids = stocked(shop, MAX_VIEWED + 3)
    for pid in ids + [ids[0]]:
        shop.handle(s, {"type": "nav", "page": "product", "id": pid})
    assert s.viewed[0] == ids[0] and len(s.viewed) == MAX_VIEWED and len(set(s.viewed)) == MAX_VIEWED
    shop.handle(s, {"type": "clear_viewed"})
    assert s.viewed == []


def test_reorder_adds_what_is_still_in_stock(shop):
    s = Session()
    a = stocked(shop, 1, min_qty=6)[0]
    o = order_of(shop, s, [(a, 2)])
    msg = shop.handle(s, {"type": "reorder", "id": o["id"]})
    assert s.cart == {a: 2} and msg.startswith("Added 2 items")
    one = int(np.flatnonzero((shop.qty[0] == 1) & ~shop.hidden)[0])
    s2 = Session()
    o2 = order_of(shop, s2, [(one, 1)])
    with pytest.raises(ValueError, match="none of those items"):
        shop.handle(s2, {"type": "reorder", "id": o2["id"]})          # the only unit is in that order


# ---- snapshot / restore ------------------------------------------------------------------------------------
def test_snapshot_round_trip(shop):
    s = Session()
    a, b, c = stocked(shop, 3, min_qty=5)
    o = order_of(shop, s, [(a, 2)])
    shop.set_qty(s, b, 3)
    shop.handle(s, {"type": "wish", "pid": c})
    shop.handle(s, {"type": "nav", "page": "product", "id": b})
    snap = json.loads(json.dumps(shop.snapshot(s)))
    r = Session()
    msg = shop.handle(r, {"type": "restore", "snapshot": snap})
    assert msg and "3 items" in msg
    assert r.cart == s.cart and r.wishlist == s.wishlist and r.viewed == s.viewed
    assert [x["id"] for x in r.orders] == [o["id"]] and r.orders[0]["total"] == o["total"]
    assert shop.left(r, a) == shop.left(s, a)            # restored orders still hold their stock
    assert shop.handle(r, {"type": "restore", "snapshot": snap}) is None   # once per session


def test_restore_never_trusts_the_browser(shop):
    a, b = stocked(shop, 2, min_qty=3)
    hidden = int(np.flatnonzero(shop.hidden)[0]) if shop.hidden.any() else 10**9
    big = stocked(shop, 3, min_qty=3)[2]
    snap = {"v": 1, "store": 999, "persona": "admin",
            "cart": [[a, 999], [hidden, 1], [10**9, 1], ["1", 1], [b, True], [big, 2]],
            "wishlist": [a, a, hidden, -4, "x"], "viewed": [b] * 40, "recent": ["<b>x</b>", 5, " "],
            "coupon": "HACK100",
            "orders": [{"id": "QR-DEMO-123456", "store_id": 0, "placed_at": T0 - 60, "items": [[a, 1]],
                        "coupon": "SAVE10", "slot": {"id": "express", "kind": "express", "start": T0 - 60, "end": T0 + 540},
                        "address": 7, "cancelled_at": None, "total": 1.0, "discount": 999},
                       {"id": "bad", "store_id": 0, "placed_at": T0, "items": [[a, 1]], "slot": {}},
                       {"id": "QR-DEMO-654321", "store_id": 0, "placed_at": T0 + 10**7, "items": [[a, 1]],
                        "slot": {"kind": "express", "start": T0, "end": T0 + 600}}]}
    s = Session()
    shop.handle(s, {"type": "restore", "snapshot": snap})
    assert s.store == 0 and s.persona == "regular" and s.coupon is None
    assert a not in s.cart and b not in s.cart and hidden not in s.cart and 10**9 not in s.cart   # 999, True: refused
    assert s.cart == {big: 2}
    assert s.wishlist == [a] and s.viewed == [b] and s.recent == ["<b>x</b>"]
    assert [o["id"] for o in s.orders] == ["QR-DEMO-123456"]
    o = s.orders[0]
    assert o["discount"] == 0 and o["coupon"] is None          # SAVE10 needs ₹499: dropped, not trusted
    assert o["total"] == pytest.approx(o["subtotal"] + o["delivery_fee"]) and o["address"]["id"] == 0


@pytest.mark.parametrize("seed", range(200))
def test_restore_survives_garbage(shop, seed):
    rnd = random.Random(seed)
    atoms = [None, True, 1, -1, 2**70, 1.5, float("inf"), "x", "QR-DEMO-111111", [], {}, [1, 2], {"a": 1}]

    def junk(d=0):
        if d > 2 or rnd.random() < .4:
            return rnd.choice(atoms)
        if rnd.random() < .5:
            return [junk(d + 1) for _ in range(rnd.randint(0, 4))]
        keys = ["v", "store", "persona", "cart", "wishlist", "viewed", "recent", "coupon", "orders", "items",
                "slot", "kind", "start", "end", "id", "placed_at", "store_id", "cancelled_at"]
        return {rnd.choice(keys): junk(d + 1) for _ in range(rnd.randint(0, 6))}

    snap = junk()
    if isinstance(snap, dict):
        snap["v"] = 1
    s = Session()
    try:
        shop.handle(s, {"type": "restore", "snapshot": snap})
    except Exception as e:  # noqa: BLE001 - the point is that nothing escapes
        pytest.fail(f"restore raised {e!r} on {snap!r}")
    shop.cart_view(s)
    for p in ("home", "orders", "wishlist", "checkout"):
        s.route = {"page": p}
        shop.page(s)


def test_restore_only_applies_to_a_fresh_session(shop):
    a = stocked(shop)[0]
    s = Session()
    shop.set_qty(s, a, 1)
    assert shop.handle(s, {"type": "restore", "snapshot": {"v": 1, "cart": [[a, 5]]}}) is None
    assert s.cart == {a: 1}


def test_restore_recomputes_first_order_coupons_in_order(shop):
    s = Session()
    ids = stocked(shop, 40, min_qty=5)
    for pid in ids[:20]:
        shop.set_qty(s, pid, 1)
        if shop.cart_view(s)["subtotal"] >= 260:
            break
    shop.handle(s, {"type": "set_coupon", "code": "WELCOME50"})
    first = order_of(shop, s, [])
    for pid in ids[20:]:
        shop.set_qty(s, pid, 1)
    second = order_of(shop, s, [])                        # same clock: the two orders have equal times
    snap = json.loads(json.dumps(shop.snapshot(s)))
    snap["orders"][0]["coupon"] = "WELCOME50"             # claim the welcome offer on the newer order too
    r = Session()
    shop.handle(r, {"type": "restore", "snapshot": snap})
    got = {o["id"]: o["discount"] for o in r.orders}
    assert got == {first["id"]: 50, second["id"]: 0}
