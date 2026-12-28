"""Assistant on the commerce features: order status, reorder and wishlist go through the usual proposal and a
yes; mid-conversation diet statements are acknowledged; a "no" that lifts the veg setting is a diet change."""
import numpy as np
import pytest

from quickrank.artifacts import load_bundle
from quickrank.assistant.agent import ShoppingAssistant
from quickrank.serving.app import _personas
from quickrank.storage import db
from quickrank.storefront.shop import Session, Shop


@pytest.fixture(scope="module")
def shop(artifacts):
    b = load_bundle(str(artifacts))
    conn = db.connect(str(artifacts / "quickrank.db"))
    qty, _ = db.read_inventory(conn, b.n_stores, len(b.products))
    rows = list(conn.execute("SELECT store_id, name, city FROM stores ORDER BY store_id"))
    conn.close()
    return Shop(b, qty.copy(), {int(i): f"{n}, {c}" for i, n, c in rows}, _personas(b))


def ordered(shop, veg=True, n=2):
    s = Session()
    m = (shop.qty[0] > 6) & ~shop.hidden & (shop.veg if veg else True)
    ids = [int(i) for i in np.flatnonzero(m)[:n]]
    for i in ids:
        shop.set_qty(s, i, 2)
    shop.handle(s, {"type": "place_order"})
    return s, ids


def test_order_status_without_and_with_orders(shop):
    a = ShoppingAssistant(shop, Session())
    assert "haven't placed" in a.respond("where is my order")["reply"]
    s, _ = ordered(shop)
    a = ShoppingAssistant(shop, s)
    r = a.respond("mera order kahan hai")
    assert s.order["id"] in r["reply"] and "simulated" in r["reply"] and r["grounding"]["grounded"]
    assert r["proposal"] is None and not s.cart


@pytest.mark.parametrize("ask", ["order it again", "repeat my last order", "reorder", "pichla order dobara"])
def test_reorder_is_a_proposal_that_needs_a_yes(shop, ask):
    s, ids = ordered(shop)
    a = ShoppingAssistant(shop, s)
    r = a.respond(ask)
    assert r["proposal"] and not s.cart, "nothing may change before the shopper says yes"
    assert {x["product_id"] for x in r["proposal"]["lines"]} == set(ids)
    assert a.respond("ok add these")["proposal"] and not s.cart          # asks again, still no change
    a.respond("yes")
    assert s.cart == {i: 2 for i in ids}


def test_reorder_then_no_changes_nothing(shop):
    s, _ = ordered(shop)
    a = ShoppingAssistant(shop, s)
    a.respond("reorder")
    a.respond("no")
    assert not s.cart and "nothing waiting" in a.respond("yes")["reply"]


def test_a_stale_reorder_token_is_refused(shop):
    s, _ = ordered(shop)
    a = ShoppingAssistant(shop, s)
    tok = a.respond("reorder")["proposal"]["confirmation"]
    a.respond("where is my order")                                        # moving on withdraws the proposal
    a.respond("yes", tok)
    assert not s.cart


def test_wishlist_read_and_add_respects_veg(shop):
    s = Session()
    veg = int(np.flatnonzero((shop.qty[0] > 3) & shop.veg & ~shop.hidden)[0])
    nonveg = np.flatnonzero((shop.qty[0] > 3) & ~shop.veg & ~shop.hidden)
    a = ShoppingAssistant(shop, s)
    assert "empty" in a.respond("show my wishlist")["reply"]
    shop.handle(s, {"type": "wish", "pid": veg})
    if len(nonveg):
        shop.handle(s, {"type": "wish", "pid": int(nonveg[0])})
    r = a.respond("show my wishlist")
    assert r["proposal"] is None and shop.title[veg] in r["reply"]
    a.respond("I am vegetarian")
    r = a.respond("add my wishlist to cart")
    assert r["proposal"] and all(shop.veg[x["product_id"]] for x in r["proposal"]["lines"]) and not s.cart
    a.respond("yes")
    assert s.cart == {veg: 1}


def test_mid_conversation_diet_changes_are_acknowledged(shop):
    a = ShoppingAssistant(shop, Session())
    a.respond("oats dikhao")
    assert "(Noted: vegetarian only" in a.respond("strictly vegetarian ghar hai hamara")["reply"]
    assert "non-veg products are included again" in a.respond("non veg bhi chalega")["reply"]
    a.respond("eggs")
    r = a.respond("main veg hu")                       # after an egg search: noted, not an empty egg search
    assert r["reply"].startswith("Noted: I'll keep to vegetarian") and not r["products"]


def test_no_plus_lift_is_a_diet_change(shop):
    s = Session()
    a = ShoppingAssistant(shop, s)
    a.respond("breakfast for 2 under 300")
    a.respond("I am vegetarian")
    r = a.respond("no actually non veg bhi chalega")
    assert "included again" in r["reply"] and not a.state.prefs_veg and not s.cart
