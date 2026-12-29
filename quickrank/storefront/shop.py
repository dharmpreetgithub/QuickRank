"""Storefront back end for the Streamlit demo: turns UI events into view models using the real engines.

No Streamlit in here, so it is unit-testable. Everything shown comes from the `artifacts-v2` release:
  * the dark store (simulated, shoppable): QuickRank's SearchEngine (query understanding, hybrid BM25 +
    dense retrieval, click-debiased LambdaMART, stock-aware demotion, substitutes), simulated prices and
    per-store stock;
  * the Amazon catalogue (real, 1,215,854 products, view only): LiteCatalogEngine (BM25 + two-tower/FAISS +
    reciprocal-rank fusion + LightGBM LambdaMART). The dataset has no prices or images, so these products
    cannot go into the cart.
Nothing is invented: there is no discount data, so no product discounts. Delivery fee and time, the demo coupons
(offers.py), delivery slots, demo addresses and order tracking (orders.py) are simulated and labelled so by the UI.
Placing a demo order takes its items out of that visitor's view of the store's stock (never anyone else's).
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from quickrank.storefront import offers as offers_mod
from quickrank.storefront import orders as orders_mod

DELIVERY_FEE = 25.0            # simulated
FREE_DELIVERY_FROM = 199.0     # simulated
DELIVERY_MINUTES = 10          # simulated
SORTS = ("relevance", "price_asc", "price_desc", "unit_price")
FILTER_KEYS = ("veg", "in_stock", "brand", "category", "type", "min_price", "max_price")
PRICE_BANDS = ((None, 50), (50, 100), (100, 200), (200, 500), (500, None))     # ₹, min inclusive, max inclusive
# Editorial collections: groups of product types written for this demo (not data from the catalogue). A collection
# shows the in-stock products of its types, most bought first in the simulated logs.
COLLECTIONS = {
    "breakfast": ("Breakfast table", "Milk, bread, eggs, butter, oats, cornflakes, tea and coffee",
                  ("milk", "bread", "eggs", "butter", "oats", "cornflakes", "tea", "coffee", "juice")),
    "dal_chawal": ("Dal-chawal pantry", "Rice, atta, dals, oil, ghee and everyday spices",
                   ("rice", "atta", "toor_dal", "moong_dal", "besan", "cooking_oil", "ghee", "salt", "turmeric", "cumin")),
    "chai_time": ("Chai-time snacks", "Tea with biscuits, rusk, namkeen and cake",
                  ("tea", "biscuits", "rusk", "namkeen", "cake")),
    "party": ("Party night", "Soft drinks, chips, popcorn, namkeen, ice cream and chocolate",
              ("soft_drink", "chips", "popcorn", "namkeen", "ice_cream", "chocolate", "energy_drink")),
    "sabzi": ("Daily sabzi", "Onion, tomato, potato, garlic, ginger, chillies, coriander and lemon",
              ("onion", "tomato", "potato", "garlic", "ginger", "green_chilli", "coriander", "lemon")),
    "cleaning": ("Cleaning kit", "Detergent, dishwash, floor cleaner, garbage bags and tissues",
                 ("detergent", "dishwash", "floor_cleaner", "garbage_bags", "tissues")),
}
MAX_WISHLIST = 50
MAX_VIEWED = 12
SNAPSHOT_VERSION = 1
CATEGORY_ORDER = ["fruits_vegetables", "dairy", "bakery", "staples", "snacks", "beverages", "instant_food",
                  "sweets_chocolates", "meat_eggs", "personal_care", "household", "baby_care"]


@dataclass
class Session:
    """Per-visitor state. Lives in st.session_state; never shared between visitors, never persisted."""
    store: int = 0
    persona: str = "regular"
    cart: dict[int, int] = field(default_factory=dict)        # product_id -> quantity
    recent: list[str] = field(default_factory=list)
    route: dict = field(default_factory=lambda: {"page": "home"})
    wishlist: list[int] = field(default_factory=list)          # newest first
    viewed: list[int] = field(default_factory=list)            # recently viewed products, newest first
    orders: list[dict] = field(default_factory=list)           # demo orders, newest first
    coupon: str | None = None                                  # a code from offers.OFFERS
    slot: str = "express"
    address: int = 0
    restored: bool = False                                     # a saved snapshot was applied (once per session)

    @property
    def order(self) -> dict | None:
        """The most recent demo order."""
        return self.orders[0] if self.orders else None


class Shop:
    def __init__(self, bundle, base_qty: np.ndarray, stores: dict[int, str], personas: dict, catalog=None):
        self.b = bundle
        self.eng = bundle.engine
        self.p = bundle.products
        self.hidden = mispriced(bundle.products)   # simulator pricing bug, see mispriced()
        self.qty = base_qty.copy()                 # (n_stores, n_products), read-only
        self.qty[:, self.hidden] = 0
        self.stores = stores
        self.personas = personas
        self.catalog = catalog                     # LiteCatalogEngine or None
        p = self.p
        self.title = p.title.to_numpy(object)
        self.brand = p.brand.to_numpy(object)
        self.price = p.price.to_numpy(float)
        self.size = p.size_text.to_numpy(object)
        self.size_base = p.size_base.to_numpy(float)
        self.size_unit = p.size_unit.to_numpy(object)
        # the simulated catalogue marks some non-veg flavours veg ("Chicken Instant Noodles"); trust the title too
        from quickrank.data.catalog_checks import veg_contradictions
        self.veg = p.veg.to_numpy(bool) & ~veg_contradictions(p).to_numpy(bool)
        self.cat = p.category.to_numpy(object)
        self.type = p.type_display.to_numpy(object)
        self.type_id = p.type_id.to_numpy(int)
        self.type_key = p.type_key.to_numpy(object)
        self.cat_display = dict(zip(p.category, p.category_display))
        self.buys = np.asarray(self.eng.stats.buys, float)
        self._vocab = None
        self.store_meta = [{"id": int(i), "name": n.split(",")[0], "city": n.split(", ", 1)[-1],
                            "in_stock": int((self.qty[int(i)] > 0).sum())} for i, n in sorted(stores.items())]
        self.n_shown = int((~self.hidden).sum())
        self.metrics: dict = {}
        self.clock = time.time                     # injectable for tests (order tracking moves with the clock)
        self.popular: list[str] = []               # most frequent queries in the simulated search logs
        # pack sizes of one product: same brand, type and variant (e.g. one milk in 500 ml, 1 l and 6 l)
        key = p.brand.astype(str) + "|" + p.type_id.astype(str) + "|" + p.variant.astype(str)
        self._pack = {}
        for i, k in enumerate(key.to_numpy(object)):
            self._pack.setdefault(k, []).append(i)
        self._pack_key = key.to_numpy(object)
        self.collections = {k: (t, d, tuple(x for x in types if x in set(self.type_key)))
                            for k, (t, d, types) in COLLECTIONS.items()}

    # ---- UI events ------------------------------------------------------------------------------------
    def handle(self, s: Session, evt: dict) -> str | None:
        """Apply one UI event to a visitor's session. Returns a message to show the visitor, if any.
        Raises ValueError with a visitor-readable message for actions that cannot be done."""
        t = evt.get("type")
        r = s.route
        if t == "nav":
            page = evt.get("page")
            if page == "category":
                if evt.get("key") not in self.cat_display:
                    raise ValueError("unknown category")
                s.route = {"page": "category", "key": str(evt["key"]), "sort": "relevance", "filters": {}}
            elif page == "product":
                pid = self._pid(evt.get("id"))
                s.route = {"page": "product", "id": pid}
                if not self.hidden[pid]:
                    s.viewed[:] = [pid] + [i for i in s.viewed if i != pid][:MAX_VIEWED - 1]
            elif page == "collection":
                if evt.get("key") not in self.collections:
                    raise ValueError("unknown collection")
                s.route = {"page": "collection", "key": str(evt["key"]), "sort": "relevance", "filters": {}}
            elif page == "order":
                s.route = {"page": "order", "id": self._order(s, evt.get("id"))["id"]}
            elif page in ("home", "checkout", "insights", "wishlist", "orders"):
                s.route = {"page": page}
        elif t == "search":
            s.route = {"page": "search", "q": str(evt.get("q", ""))[:100], "sort": "relevance", "filters": {},
                       "remember": not evt.get("live")}
        elif t == "refine" and r["page"] in ("search", "category", "collection"):
            sort = evt.get("sort") if evt.get("sort") in SORTS else "relevance"
            s.route = {**r, "sort": sort, "filters": clean_filters(evt.get("filters")), "remember": False}
        elif t == "cart_set":
            self.set_qty(s, int(evt["pid"]), int(evt["qty"]))
        elif t == "swap":
            self.swap(s, int(evt["pid"]))
        elif t == "set_store":
            sid = int(evt["store"])
            if sid not in self.stores:
                raise ValueError("unknown store")
            s.store = sid
            na = self.cart_view(s)["unavailable"]
            return f"Now shopping at {self.stores[sid]}." + (
                f" {na} cart item{'s are' if na > 1 else ' is'} not available here." if na else "")
        elif t == "set_persona":
            if evt.get("persona") not in self.personas:
                raise ValueError("unknown shopper")
            s.persona = evt["persona"]
            return f"Now shopping as: {self.personas[s.persona]['label']}"
        elif t == "place_order":
            o = self.place_demo_order(s)
            s.route = {"page": "order", "id": o["id"], "just_placed": True}
        elif t == "clear_recent":
            s.recent.clear()
        elif t == "clear_viewed":
            s.viewed.clear()
        elif t == "wish":
            pid = self._pid(evt.get("pid"))
            if pid in s.wishlist:
                s.wishlist.remove(pid)
                return "Removed from your wishlist."
            if self.hidden[pid]:
                raise ValueError("this product is not listed in the demo")
            s.wishlist.insert(0, pid)
            del s.wishlist[MAX_WISHLIST:]
            return "Saved to your wishlist."
        elif t == "set_coupon":
            code = evt.get("code")
            if code is None or code == "":
                s.coupon = None
                return "Coupon removed."
            code = str(code).strip().upper()[:20]
            if code not in offers_mod.BY_CODE:
                raise ValueError(f"no demo coupon called {code}")
            s.coupon = code
            c = self.cart_view(s)["coupon"]
            return (f"{code} applied: ₹{c['discount']:g} off (simulated offer)." if c["eligible"]
                    else f"{code} saved, but it does not apply yet: {c['reason']}.")
        elif t == "set_slot":
            sid = str(evt.get("slot", ""))
            if sid not in {x["id"] for x in orders_mod.slots(self.clock(), DELIVERY_MINUTES)}:
                raise ValueError("that delivery slot is no longer available")
            s.slot = sid
        elif t == "set_address":
            a = int(evt.get("address", -1))
            if a not in (0, 1):
                raise ValueError("unknown address")
            s.address = a
        elif t == "cancel_order":
            o = self.cancel_order(s, evt.get("id"))
            return f"Demo order {o['id']} cancelled. Its items are back in stock."
        elif t == "reorder":
            return self.reorder(s, evt.get("id"))
        elif t == "restore":
            return self.restore(s, evt.get("snapshot"))
        elif t == "forget":                                  # in place: the assistant shares this Session object
            fresh = Session()
            for f in ("store", "persona", "cart", "recent", "route", "wishlist", "viewed", "orders", "coupon", "slot",
                      "address"):
                setattr(s, f, getattr(fresh, f))
            s.restored = True
            return "Cleared this visit: cart, wishlist, recently viewed and demo orders."
        return None

    def page(self, s: Session) -> dict:
        """The view model of the visitor's current page."""
        r = s.route
        p = r["page"]
        if p == "search":
            recent = list(s.recent)
            v = self.search(s, r["q"], r.get("sort", "relevance"), r.get("filters"))
            if not r.get("remember"):
                s.recent[:] = recent                 # as-you-type and refined searches don't go into history
            return v
        if p == "category":
            return self.category(s, r["key"], r.get("sort", "relevance"), r.get("filters"))
        if p == "collection":
            return self.collection(s, r["key"], r.get("sort", "relevance"), r.get("filters"))
        if p == "product":
            return self.product(s, r["id"])
        if p == "checkout":
            return self.checkout(s)
        if p == "order":
            return {"page": "order", "order": self.order_view(s, self._order(s, r.get("id"))),
                    "just_placed": bool(r.get("just_placed"))}
        if p == "orders":
            return {"page": "orders", "orders": [self.order_view(s, o) for o in s.orders]}
        if p == "wishlist":
            ids = [i for i in s.wishlist if not self.hidden[i]]
            return {"page": "wishlist", "products": self.cards(ids, s)}
        if p == "insights":
            return {"page": "insights", "metrics": self.metrics}
        return self.home(s)

    # ---- small helpers ------------------------------------------------------------------------------
    def card(self, pid: int, store: int, qty_in_cart: int = 0, s: Session | None = None) -> dict:
        pid = int(pid)
        left = self.left(s, pid, store)
        return {"id": pid, "title": self.title[pid], "brand": self.brand[pid], "size": self.size[pid],
                "price": float(self.price[pid]), "veg": bool(self.veg[pid]), "category": self.cat[pid],
                "category_display": self.cat_display[self.cat[pid]], "type": self.type[pid], "type_key": self.type_key[pid],
                "in_stock": left > 0, "low_stock": 0 < left <= 3, "left": left, "in_cart": qty_in_cart}

    def cards(self, ids, s: Session) -> list[dict]:
        return [self.card(i, s.store, s.cart.get(int(i), 0), s) for i in ids]

    # ---- stock: the store's simulated stock, minus what this visitor's active demo orders took from it
    def reserved(self, s: Session | None, store: int) -> dict[int, int]:
        out: dict[int, int] = {}
        for o in (s.orders if s is not None else ()):
            if o["store_id"] == store and not o.get("cancelled_at"):
                for it in o["items"]:
                    out[it["id"]] = out.get(it["id"], 0) + it["qty"]
        return out

    def stock_left(self, store: int, s: Session | None = None) -> np.ndarray:
        q = self.qty[store]
        res = self.reserved(s, store)
        if not res:
            return q
        q = q.copy()
        for pid, n in res.items():
            q[pid] = max(0, q[pid] - n)
        return q

    def left(self, s: Session | None, pid: int, store: int | None = None) -> int:
        store = s.store if store is None else store
        return max(0, int(self.qty[store, pid]) - self.reserved(s, store).get(int(pid), 0))

    def in_stock(self, store: int, s: Session | None = None) -> np.ndarray:
        return self.stock_left(store, s) > 0

    def _pid(self, v) -> int:
        try:
            pid = int(v)
        except (TypeError, ValueError):
            raise ValueError("unknown product") from None
        if not 0 <= pid < len(self.title):
            raise ValueError("unknown product")
        return pid

    def _order(self, s: Session, oid) -> dict:
        o = next((o for o in s.orders if o["id"] == oid), None)
        if o is None:
            raise ValueError("unknown order")
        return o

    def user(self, s: Session):
        return self.personas.get(s.persona, {}).get("user_id")

    def unit_price(self, pid: int) -> float:
        base = self.size_base[pid] if self.size_base[pid] > 0 else 1.0
        per = {"ml": 1000.0, "g": 1000.0, "pc": 1.0}.get(self.size_unit[pid], 1.0)
        return float(self.price[pid] / base * per)        # per litre / per kg / per piece

    # ---- vocabulary for instant suggestions (real catalogue strings, shown client-side) -------------
    def vocab(self) -> dict:
        if self._vocab is None:
            types = sorted(set(self.type))
            brands = sorted(set(self.brand))
            titles = sorted(set(self.title[~self.hidden]))
            self._vocab = {"types": types, "brands": brands, "titles": titles,
                           "categories": [{"key": c, "display": self.cat_display[c]} for c in CATEGORY_ORDER],
                           "collections": [{"key": k, "title": t, "note": d} for k, (t, d, _) in self.collections.items()],
                           "popular": list(self.popular)}
        return self._vocab

    # ---- cart ---------------------------------------------------------------------------------------
    def set_qty(self, s: Session, pid: int, qty: int) -> None:
        pid, qty = self._pid(pid), max(0, min(int(qty), 20))
        left = self.left(s, pid)
        if qty and not left > 0 and s.cart.get(pid, 0) < qty:
            raise ValueError("out of stock at this store")
        qty = min(qty, max(left, s.cart.get(pid, 0)))   # cannot exceed store stock
        if qty:
            s.cart[pid] = qty
        else:
            s.cart.pop(pid, None)

    def cart_view(self, s: Session) -> dict:
        items, subtotal, count = [], 0.0, 0
        stock = self.in_stock(s.store, s)
        for pid, q in s.cart.items():
            c = self.card(pid, s.store, q, s)
            c["qty"] = q
            c["line_total"] = round(c["price"] * q, 2)
            c["available"] = bool(stock[pid])
            if c["available"]:
                subtotal += c["line_total"]
                count += q
            else:
                subs = self.eng.substitutes(pid, stock, 1)
                c["swap"] = self.card(subs[0], s.store, 0, s) if len(subs) else None
            items.append(c)
        fee = 0.0 if subtotal == 0 or subtotal >= FREE_DELIVERY_FROM else DELIVERY_FEE
        lines = [(i["category"], i["line_total"]) for i in items if i["available"]]
        placed = sum(1 for o in s.orders if not o.get("cancelled_at"))
        offers = offers_mod.evaluate_all(lines, placed) if count else []
        coupon = next((o for o in offers if o["code"] == s.coupon), None) if s.coupon else None
        if s.coupon and coupon is None:            # empty cart: keep the code, nothing to take off
            coupon = {**offers_mod.evaluate(offers_mod.BY_CODE[s.coupon], [], placed), "discount": 0.0}
        discount = coupon["discount"] if coupon and coupon["eligible"] else 0.0
        return {"items": items, "count": count, "subtotal": round(subtotal, 2), "delivery_fee": fee,
                "free_delivery_from": FREE_DELIVERY_FROM, "to_free": round(max(0.0, FREE_DELIVERY_FROM - subtotal), 2),
                "discount": discount, "coupon": coupon, "offers": offers,
                "total": round(subtotal - discount + fee, 2), "unavailable": sum(1 for i in items if not i["available"])}

    def swap(self, s: Session, pid: int) -> None:
        stock = self.in_stock(s.store, s)
        subs = self.eng.substitutes(int(pid), stock, 1)
        q = s.cart.pop(int(pid), 0)
        if len(subs) and q:
            new = int(subs[0])
            s.cart[new] = min(s.cart.get(new, 0) + q, self.left(s, new))

    # ---- checkout and demo orders
    def checkout(self, s: Session) -> dict:
        now = self.clock()
        sl = orders_mod.slots(now, DELIVERY_MINUTES)
        if s.slot not in {x["id"] for x in sl}:     # the booked hour has passed: back to express
            s.slot = "express"
        city = self.stores[s.store].split(", ", 1)[-1]
        return {"page": "checkout", "slots": sl, "slot": s.slot, "addresses": orders_mod.addresses(city),
                "address": s.address, "now": now}

    def place_demo_order(self, s: Session) -> dict:
        cv = self.cart_view(s)
        if not cv["count"]:
            raise ValueError("cart is empty")
        now = self.clock()
        slot = next((x for x in orders_mod.slots(now, DELIVERY_MINUTES) if x["id"] == s.slot), None)
        if slot is None:
            s.slot = "express"
            raise ValueError("that delivery slot has passed; choose another")
        city = self.stores[s.store].split(", ", 1)[-1]
        items = [{"id": i["id"], "title": i["title"], "size": i["size"], "category": i["category"],
                  "type_key": i["type_key"], "price": i["price"], "qty": i["qty"], "line_total": i["line_total"]}
                 for i in cv["items"] if i["available"]]
        ids = {o["id"] for o in s.orders}
        oid = f"QR-DEMO-{random.randint(100000, 999999)}"
        while oid in ids:
            oid = f"QR-DEMO-{random.randint(100000, 999999)}"
        order = {"id": oid, "store_id": s.store, "store": self.stores[s.store], "placed_at": now,
                 "items": items, "subtotal": cv["subtotal"], "discount": cv["discount"],
                 "coupon": cv["coupon"]["code"] if cv["discount"] else None,
                 "delivery_fee": cv["delivery_fee"], "total": cv["total"],
                 "slot": {k: slot[k] for k in ("id", "kind", "start", "end")},
                 "address": orders_mod.addresses(city)[s.address], "cancelled_at": None}
        s.orders.insert(0, order)
        del s.orders[orders_mod.MAX_ORDERS:]
        shipped = {i["id"] for i in items}
        s.cart = {pid: q for pid, q in s.cart.items() if pid not in shipped}  # unavailable items stay
        s.coupon, s.slot = None, "express"
        return order

    def orders_brief(self, s: Session) -> list[dict]:
        """Small summaries for the header menu and the home page's order strip."""
        return [{"id": o["id"], "total": o["total"], "n_items": sum(i["qty"] for i in o["items"]),
                 "slot": o["slot"], "status": orders_mod.status(o, self.clock())} for o in s.orders]

    def order_view(self, s: Session, o: dict) -> dict:
        return {**o, "status": orders_mod.status(o, self.clock()), "now": self.clock()}

    def cancel_order(self, s: Session, oid) -> dict:
        o = self._order(s, oid)
        st = orders_mod.status(o, self.clock())
        if not st["can_cancel"]:
            raise ValueError("this demo order can no longer be cancelled" if st["key"] != "cancelled"
                             else "this demo order is already cancelled")
        o["cancelled_at"] = self.clock()
        return o

    def reorder(self, s: Session, oid) -> str:
        """Put the items of a past demo order back in the cart, as far as this store has them now."""
        o = self._order(s, oid)
        added, short = 0, []
        for it in o["items"]:
            pid = it["id"]
            if self.hidden[pid]:
                short.append(it["title"])
                continue
            have = s.cart.get(pid, 0)
            want = min(have + it["qty"], 20)
            can = min(want, max(have, self.left(s, pid)))
            if can > have:
                s.cart[pid] = can
                added += can - have
            if can < want:
                short.append(it["title"])
        if not added:
            raise ValueError("none of those items are in stock at this store now")
        msg = f"Added {added} item{'s' if added > 1 else ''} to your cart."
        return msg + (f" Not enough stock here for: {', '.join(short[:3])}." if short else "")

    # ---- pages --------------------------------------------------------------------------------------
    def home(self, s: Session) -> dict:
        stock = self.in_stock(s.store, s)
        veg_only = bool(self.personas.get(s.persona, {}).get("veg"))
        if veg_only:                                          # a vegetarian shopper's shelves show veg products only
            stock = stock & self.veg
        order = np.argsort(-self.buys, kind="stable")
        best = [int(i) for i in order if stock[i]][:12]
        sections = [{"id": "bestsellers", "title": f"Bestsellers at {self.stores[s.store].split(',')[0]}",
                     "note": "most bought in the simulated order logs, in stock here",
                     "products": self.cards(best, s)}]
        picked = [i for i in self.picked_for_you(s) if self.veg[i] or not veg_only]
        if picked:
            sections.append({"id": "for_you", "title": f"Picked for you · {self.personas[s.persona]['label']}",
                             "note": "ranked by the personalised LambdaMART from this demo shopper's simulated history",
                             "products": self.cards(picked, s)})
        cheap = [int(i) for i in order if stock[i] and self.price[i] <= 49][:12]
        sections.append({"id": "budget", "title": "Budget picks under ₹49", "note": "simulated prices, in stock here",
                         "products": self.cards(cheap, s)})
        for c in CATEGORY_ORDER:
            ids = [int(i) for i in order if stock[i] and self.cat[i] == c][:10]
            if not ids:                                       # e.g. Meat, Fish & Eggs for a vegetarian shopper
                continue
            sections.append({"id": f"cat_{c}", "title": self.cat_display[c], "category": c,
                             "products": self.cards(ids, s)})
        in_stock = self.in_stock(s.store, s)                     # category tiles count everything in stock
        counts = {c: int(((self.cat == c) & in_stock).sum()) for c in CATEGORY_ORDER}
        return {"page": "home", "sections": sections, "category_counts": counts}

    def picked_for_you(self, s: Session, k: int = 12) -> list[int]:
        user = self.user(s)
        if user is None:
            return []
        stats = self.eng.stats
        top_types = np.argsort(-stats.u_type_buy[user], kind="stable")[:4]
        types = self.b.retrieval["types"]
        stock = self.in_stock(s.store, s)
        out, seen = [], set()
        for t in top_types:
            if stats.u_type_buy[user][t] <= 0:
                continue
            r = self.eng.search(types[int(t)], user, stock, 6, "ltr", "filter", None)
            for i in r.ids:
                if int(i) not in seen and stock[i]:
                    seen.add(int(i))
                    out.append(int(i))
        return out[:k]

    def category(self, s: Session, key: str, sort: str = "relevance", filters: dict | None = None) -> dict:
        if key not in self.cat_display:
            raise ValueError("unknown category")
        stock = self.in_stock(s.store, s)
        ids = np.flatnonzero((self.cat == key) & ~self.hidden)
        ids = ids[np.argsort(-self.buys[ids], kind="stable")]
        ids = self._filter(ids, filters or {}, stock)
        ids = self._sort(ids, sort, stock)
        allc = np.flatnonzero((self.cat == key) & ~self.hidden)
        types = sorted(set(self.type[allc]))
        counts = {t: int(((self.type[allc] == t) & stock[allc]).sum()) for t in types}
        return {"page": "category", "category": key, "title": self.cat_display[key], "sort": sort,
                "filters": filters or {}, "types": types, "type_counts": counts,
                "brands": sorted(set(self.brand[self.cat == key])),
                "products": self.cards(ids, s), "total": int(len(ids)), "in_stock": int(stock[ids].sum())}

    def collection(self, s: Session, key: str, sort: str = "relevance", filters: dict | None = None) -> dict:
        if key not in self.collections:
            raise ValueError("unknown collection")
        title, note, tkeys = self.collections[key]
        stock = self.in_stock(s.store, s)
        member = np.isin(self.type_key, tkeys) & ~self.hidden
        ids = np.flatnonzero(member & stock)                       # a collection shows only what can be delivered
        ids = ids[np.argsort(-self.buys[ids], kind="stable")]
        ids = self._filter(ids, filters or {}, stock)
        ids = self._sort(ids, sort, stock)
        types = [self.type[np.flatnonzero(self.type_key == t)[0]] for t in tkeys]
        counts = {t: int(((self.type == t) & member & stock).sum()) for t in types}
        return {"page": "collection", "collection": key, "title": title, "note": note, "sort": sort,
                "filters": filters or {}, "types": types, "type_counts": counts,
                "brands": sorted(set(self.brand[member])), "products": self.cards(ids, s), "total": int(len(ids)),
                "in_stock": int(len(ids))}

    def pack_sizes(self, s: Session, pid: int) -> list[dict]:
        """The same product (brand, type, variant) in its other pack sizes, smallest first, with unit prices."""
        ids = [i for i in self._pack[self._pack_key[pid]] if not self.hidden[i]]
        if len(ids) < 2:
            return []
        ids.sort(key=lambda i: self.size_base[i])
        return [{**self.card(i, s.store, s.cart.get(i, 0), s), "unit_price": round(self.unit_price(i), 2),
                 "current": i == pid} for i in ids]

    def product(self, s: Session, pid: int) -> dict:
        pid = int(pid)
        if self.hidden[pid]:
            raise ValueError("this product is not listed in the demo")
        stock = self.in_stock(s.store, s)
        same = np.flatnonzero(self.type_id == self.type_id[pid])
        same = [int(i) for i in same[np.argsort(-self.buys[same], kind="stable")] if i != pid and stock[i]][:10]
        subs = [] if stock[pid] else [int(i) for i in self.eng.substitutes(pid, stock, 6)]
        other = [{"store": self.stores[st], "id": st, "left": self.left(s, pid, st)}
                 for st in self.stores if st != s.store and self.left(s, pid, st) > 0][:5]
        return {"page": "product", "product": self.card(pid, s.store, s.cart.get(pid, 0), s),
                "unit_price": round(self.unit_price(pid), 2),
                "unit": {"ml": "litre", "g": "kg"}.get(self.size_unit[pid], "piece"),
                "similar": self.cards(same, s), "substitutes": self.cards(subs, s), "other_stores": other,
                "sizes": self.pack_sizes(s, pid)}

    def search(self, s: Session, q: str, sort: str = "relevance", filters: dict | None = None,
               amazon: bool = True) -> dict:
        q = re.sub(r"\s+", " ", q or "").strip()[:100]
        if not q:
            return {"page": "search", "query": "", "products": [], "unavailable": [], "amazon": None}
        stock = self.in_stock(s.store, s)
        # "demote" ranks in-stock items exactly as the shipped "filter" policy does and also reports the best
        # out-of-stock matches; the grid keeps only in-stock items, the rest go to "not available here".
        r = self.eng.search(q, self.user(s), stock, 60, "ltr", "demote", None)
        pq = r.parsed
        ids = np.asarray(r.ids, int)
        ids = ids[stock[ids]] if len(ids) else ids
        rank = {int(i): n for n, i in enumerate(ids)}
        flt = filters or {}
        ids = self._filter(ids, flt, stock)
        # Sorting by price would pull the weak tail matches (mango, ketchup... for "onion") to the top. When the
        # top results agree on one product type, price sorts stay within that type and say how many are left out.
        scope = None
        if sort != "relevance" and len(ids):
            top = [self.type_id[i] for i in ids[:10]]
            focus = max(set(top), key=top.count)
            if top.count(focus) >= 6:
                keep = self.type_id[ids] == focus
                scope = {"type": self.type[ids[keep][0]], "left_out": int((~keep).sum())}
                ids = ids[keep]
        ids = self._sort(ids, sort, stock, rank)
        shown = {int(i) for i in ids}
        unavailable = []
        for pid in [int(i) for i in r.unavailable_exact if int(i) not in shown and not self.hidden[int(i)]][:3]:
            unavailable.append({"product": self.card(pid, s.store, s.cart.get(pid, 0), s),
                                "substitutes": self.cards(self.eng.substitutes(pid, stock, 3), s)})
        cats = self.b.retrieval["categories"]
        interp = {"query": q, "rewritten": pq.rewritten, "corrections": dict(pq.corrections),
                  "size": f"{pq.size.value:g} {pq.size.unit}" if pq.size is not None else None,
                  "category": self.cat_display.get(cats[pq.category_id]) if pq.category_id is not None else None}
        interp["changed"] = bool(interp["corrections"]) or pq.rewritten.lower() != q.lower()
        # No query word occurs in any product and the query names no category or product type: the results
        # come from the dense (meaning) channel alone. Usually right for a misspelling ("biskit"), but for
        # gibberish they are just the nearest items, so the page says so instead of looking like a match.
        interp["keyword_match"] = bool(not pq.tokens or pq.category_id is not None or pq.type_hints
                                       or self.eng.retriever.bm25.score(pq.tokens).any())
        base = [int(i) for i in np.asarray(r.ids, int) if not self.hidden[int(i)]]
        out = {"page": "search", "query": q, "interpretation": interp, "sort": sort, "filters": flt,
               "products": self.cards(ids, s), "unavailable": unavailable, "sort_scope": scope,
               "facets": {"categories": sorted({self.cat_display[self.cat[i]] for i in base}),
                          "brands": sorted({self.brand[i] for i in base})},
               "engine": {"name": "dark store · hybrid retrieval + click-debiased LambdaMART",
                          "candidates": int(r.n_candidates), "ms": round(r.timings_ms.get("total", 0), 1)}}
        if q.lower() not in [x.lower() for x in s.recent]:
            s.recent.insert(0, q)
            del s.recent[8:]
        out["amazon"] = self.amazon(q, 12) if amazon and self.catalog is not None else None
        return out

    def amazon(self, q: str, k: int = 12) -> dict:
        """Amazon results for a query. The catalogue engine is deterministic and read-only, so results are kept
        for the most recent queries: re-sorting, filtering or re-opening a search doesn't search 1.2M again."""
        key = (q.lower(), k)
        cache = self.__dict__.setdefault("_amazon_cache", {})
        if key in cache:
            cache[key] = cache.pop(key)                 # most recently used last
            return cache[key]
        out = self._amazon(q, k)
        cache[key] = out
        while len(cache) > 256:
            cache.pop(next(iter(cache)))
        return out

    def _amazon(self, q: str, k: int) -> dict:
        r = self.catalog.search(q, k=k)
        return {"total_products": int(self.catalog.size), "candidates": r["n_candidates"],
                "ms": round(r["timings_ms"]["total"], 1), "model": r["model"],
                "results": [{"title": h["title"], "brand": h["brand"], "color": h["color"], "asin": h["product_id"],
                             "score": round(h["score"], 3), "found_by": h["retrieved_by"]} for h in r["results"]]}

    # ---- saved state: the browser keeps a snapshot so a reload does not lose the visit ------------------------
    def snapshot(self, s: Session) -> dict:
        """What the browser stores (localStorage) for this visitor. No chat, no assistant proposals: a reload
        never restores anything that could change the cart without a fresh confirmation."""
        return {"v": SNAPSHOT_VERSION, "store": s.store, "persona": s.persona,
                "cart": [[int(p), int(q)] for p, q in s.cart.items()], "wishlist": list(s.wishlist),
                "viewed": list(s.viewed), "recent": list(s.recent), "coupon": s.coupon,
                "orders": [{"id": o["id"], "store_id": o["store_id"], "placed_at": o["placed_at"],
                            "items": [[it["id"], it["qty"]] for it in o["items"]], "coupon": o["coupon"],
                            "slot": o["slot"], "address": o["address"]["id"], "cancelled_at": o["cancelled_at"]}
                           for o in s.orders]}

    def restore(self, s: Session, snap) -> str | None:
        """Apply a snapshot sent back by the browser. It is untrusted input: every field is checked, products
        and stores must exist, quantities are capped by stock, and order bills are recomputed from the catalogue
        (a coupon that would not have applied is dropped). Applied at most once, and only to a fresh session."""
        if s.restored:
            return None
        s.restored = True
        if s.cart or s.orders or s.wishlist or not isinstance(snap, dict) or snap.get("v") != SNAPSHOT_VERSION:
            return None
        if len(json.dumps(snap, default=str)) > 64_000:
            return None
        now = self.clock()

        def pid_ok(v) -> int | None:
            return int(v) if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < len(self.title) \
                and not self.hidden[v] else None

        def num(v) -> float | None:
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) else None

        def hkey(v):                                       # only plain str/int values can be dictionary keys here
            return v if isinstance(v, (str, int)) and not isinstance(v, bool) else None

        if hkey(snap.get("store")) in self.stores:
            s.store = int(snap["store"])
        if hkey(snap.get("persona")) in self.personas:
            s.persona = snap["persona"]
        orders, seen = [], set()
        for o in (snap.get("orders") if isinstance(snap.get("orders"), list) else [])[:orders_mod.MAX_ORDERS]:
            try:
                oid, st, at = o["id"], o["store_id"], num(o["placed_at"])
                if not (isinstance(oid, str) and re.fullmatch(r"QR-DEMO-\d{6}", oid) and oid not in seen
                        and hkey(st) in self.stores and at is not None and now - 30 * 86400 <= at <= now + 60):
                    continue
                items: dict[int, int] = {}
                for pid, q in o["items"][:60]:
                    pid = pid_ok(pid)
                    if pid is not None and isinstance(q, int) and 1 <= q <= 20:
                        items[pid] = min(20, items.get(pid, 0) + q)
                sl = o["slot"]
                start, end = num(sl.get("start")), num(sl.get("end"))
                if not items or sl.get("kind") not in ("express", "scheduled") or start is None or end is None \
                        or not (at - 60 <= start <= at + 4 * 3600 and 0 < end - start <= 2 * 3600):
                    continue
                cancelled = num(o.get("cancelled_at")) if o.get("cancelled_at") is not None else None
                if o.get("cancelled_at") is not None and (cancelled is None or cancelled < at):
                    continue
                addr = o.get("address") if o.get("address") in (0, 1) else 0
                orders.append((oid, int(st), at, items, hkey(o.get("coupon")), sl, addr, cancelled))
                seen.add(oid)
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
        # oldest first, to recompute first-order coupons; the snapshot lists newest first, which breaks ties
        orders = [o for _, o in sorted(enumerate(orders), key=lambda e: (e[1][2], -e[0]))]
        built: list[dict] = []
        for oid, st, at, items, code, sl, addr, cancelled in orders:
            lines = [{"id": p, "title": self.title[p], "size": self.size[p], "category": self.cat[p],
                      "type_key": self.type_key[p], "price": float(self.price[p]), "qty": q,
                      "line_total": round(float(self.price[p]) * q, 2)} for p, q in items.items()]
            sub = round(sum(x["line_total"] for x in lines), 2)
            prior = sum(1 for b in built if not b["cancelled_at"] or b["cancelled_at"] > at)
            disc = 0.0
            if code in offers_mod.BY_CODE:
                ev = offers_mod.evaluate(offers_mod.BY_CODE[code], [(x["category"], x["line_total"]) for x in lines], prior)
                disc = ev["discount"] if ev["eligible"] else 0.0
            fee = 0.0 if sub >= FREE_DELIVERY_FROM else DELIVERY_FEE
            city = self.stores[st].split(", ", 1)[-1]
            built.append({"id": oid, "store_id": st, "store": self.stores[st], "placed_at": at, "items": lines,
                          "subtotal": sub, "discount": disc, "coupon": code if disc else None, "delivery_fee": fee,
                          "total": round(sub - disc + fee, 2),
                          "slot": {"id": str(sl.get("id", ""))[:20], "kind": sl["kind"], "start": float(sl["start"]),
                                   "end": float(sl["end"])},
                          "address": orders_mod.addresses(city)[addr], "cancelled_at": cancelled})
        s.orders = built[::-1]
        for row in (snap.get("cart") if isinstance(snap.get("cart"), list) else [])[:100]:
            if not (isinstance(row, list) and len(row) == 2):
                continue
            pid, q = pid_ok(row[0]), row[1]
            if pid is None or not isinstance(q, int) or isinstance(q, bool) or not 1 <= q <= 20:
                continue
            left = self.left(s, pid)
            s.cart[pid] = min(q, left) if left else q      # out of stock here: kept, shown with a swap
        for key, cap in (("wishlist", MAX_WISHLIST), ("viewed", MAX_VIEWED)):
            vals = snap.get(key) if isinstance(snap.get(key), list) else []
            out: list[int] = []
            for v in vals[:cap * 2]:
                v = pid_ok(v)
                if v is not None and v not in out:
                    out.append(v)
            setattr(s, key, out[:cap])
        rec = snap.get("recent") if isinstance(snap.get("recent"), list) else []
        s.recent[:] = [r.strip()[:100] for r in rec if isinstance(r, str) and r.strip()][:8]
        if hkey(snap.get("coupon")) in offers_mod.BY_CODE:
            s.coupon = snap["coupon"]
        n = sum(s.cart.values())
        return f"Restored your cart from this browser ({n} item{'s' if n != 1 else ''})." if n else None

    # ---- filtering and sorting ------------------------------------------------------------------------
    def _filter(self, ids, f: dict, stock) -> np.ndarray:
        ids = np.asarray(ids, int)
        if f.get("in_stock"):
            ids = ids[stock[ids]]
        if f.get("veg"):
            ids = ids[self.veg[ids]]
        if f.get("brand"):
            ids = ids[self.brand[ids] == f["brand"]]
        if f.get("category"):
            ids = ids[np.array([self.cat_display[self.cat[i]] == f["category"] for i in ids], bool)] if len(ids) else ids
        if f.get("type"):
            ids = ids[self.type[ids] == f["type"]]
        if f.get("min_price"):
            ids = ids[self.price[ids] >= float(f["min_price"])]
        if f.get("max_price"):
            ids = ids[self.price[ids] <= float(f["max_price"])]
        return ids

    def _sort(self, ids, sort: str, stock, rank: dict | None = None) -> np.ndarray:
        ids = np.asarray(ids, int)
        if sort not in SORTS:
            raise ValueError("unknown sort")
        if sort == "relevance":
            key = [(not stock[i], rank.get(int(i), 0) if rank else 0) for i in ids]
        elif sort == "price_asc":
            key = [(not stock[i], self.price[i]) for i in ids]
        elif sort == "price_desc":
            key = [(not stock[i], -self.price[i]) for i in ids]
        else:
            key = [(not stock[i], self.unit_price(int(i))) for i in ids]
        return ids[sorted(range(len(ids)), key=lambda j: key[j])] if len(ids) else ids


def clean_filters(raw) -> dict:
    """Filters from the browser, keeping only known keys with values of the right type."""
    out: dict = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        if k not in FILTER_KEYS or v in (None, "", False, 0):
            continue
        if k in ("veg", "in_stock"):
            out[k] = True
        elif k in ("min_price", "max_price"):
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 < v < 100_000:
                out[k] = float(v)
        elif isinstance(v, str):
            out[k] = v[:80]
    return out


def mispriced(products) -> np.ndarray:
    """Products whose simulated price fails the catalogue checks at error level (quickrank/data/catalog_checks.py).

    Release artifacts-v2 was built before the simulator's pack-pricing units bug was fixed: it compared
    grams with pieces, so "Apple 1 kg" cost Rs 11,636-27,267 and "Mango 6 pc" / "Soap 4 pc" Rs 1-4 (80 SKUs).
    The storefront hides such products rather than invent a price; a release built with the fixed
    simulator has none, so nothing is hidden there."""
    from quickrank.data.catalog_checks import validate_catalog
    bad = {i["product_id"] for i in validate_catalog(products) if i["severity"] == "error" and i["check"] != "veg_flag"}
    ids = products.product_id.to_numpy() if "product_id" in products else np.arange(len(products))
    return np.isin(ids, list(bad))


# ---- loading the release ------------------------------------------------------------------------------
def load_metrics(d: Path) -> dict:
    """Headline numbers for 'How QuickRank works', read from the release's own evaluation reports."""
    def j(p):
        return json.loads((d / p).read_text())
    rank, retr = j("esci/ranking_report.json"), j("esci/retrieval_report.json")
    serv, sim = j("catalog/serving_report.json"), j("quickcommerce/eval_report.json")
    pipe = j("quickcommerce/pipeline_report.json")
    e2e = serv["end_to_end"]
    return {"esci_lgbm": rank["test"]["lgbm_lambdamart_all_features"]["ndcg"]["mean"],
            "esci_bm25": rank["test"]["bm25_title"]["ndcg"]["mean"], "esci_test_queries": rank["data"]["queries"]["test"],
            "e2e_rerank": e2e["retrieval_plus_lgbm_rerank"]["ndcg@10"]["mean"],
            "e2e_retrieval": e2e["retrieval_only_rrf"]["ndcg@10"]["mean"], "e2e_queries": e2e["n_queries"],
            "recall_hybrid": retr["systems"]["hybrid_rrf_bm25_dense"]["recall@100"]["mean"],
            "recall_bm25": retr["systems"]["bm25"]["recall@100"]["mean"],
            "sim_quickrank": sim["systems"]["quickrank"]["ndcg"]["mean"],
            "sim_v0": sim["systems"]["v0_production"]["ndcg"]["mean"],
            "sim_v0_oos": sim["systems"]["v0_production"]["oos10"]["mean"], "sim_sessions": sim["n_sessions"],
            "catalog_size": serv["corpus_size"], "nprobe": serv["nprobe"], "world": pipe["world"]}


def load_shop(data: Path, catalog=None) -> Shop:
    """Build the shop from an extracted, verified `artifacts-v2` release directory."""
    from quickrank.artifacts import load_bundle
    from quickrank.serving.app import _personas
    from quickrank.storage import db
    b = load_bundle(str(data / "quickcommerce"))
    conn = db.connect(str(data / "quickcommerce" / "quickrank.db"))
    try:
        qty, _ = db.read_inventory(conn, b.n_stores, len(b.products))
        rows = list(conn.execute("SELECT store_id, name, city FROM stores ORDER BY store_id"))
        popular = [q for (q,) in conn.execute("SELECT query FROM search_sessions GROUP BY query "
                                              "ORDER BY COUNT(*) DESC, query LIMIT 8")]
    finally:
        conn.close()
    shop = Shop(b, qty, {int(i): f"{n}, {c}" for i, n, c in rows}, _personas(b), catalog)
    shop.popular = popular
    shop.metrics = load_metrics(data)
    return shop
