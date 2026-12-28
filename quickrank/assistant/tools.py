"""The assistant's tools: typed, validated wrappers over the storefront and QuickRank's engines.

Every product, price and stock figure the assistant can show comes out of one of these tools. Inputs are
pydantic models (an LLM planner's arguments are validated the same way); outputs are plain dicts. Only
`add_to_cart` changes anything, and only with a confirmation token issued by an earlier proposal.
"""
from __future__ import annotations

import secrets
import time
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

from quickrank.storefront.shop import Session, Shop


class ToolError(Exception):
    """A tool could not run (bad arguments, unknown product, nothing pending). Shown to the user plainly."""


# ---- inputs -------------------------------------------------------------------------------------------
class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=100)
    max_price: float | None = Field(default=None, gt=0, description="maximum price of one item, Rs")
    veg: bool | None = None
    type_key: str | None = Field(default=None, description="restrict to one product type, e.g. 'shampoo'")
    sort: Literal["relevance", "price_asc", "price_desc", "unit_price"] = "relevance"
    k: int = Field(default=5, ge=1, le=20)


class ProductIn(BaseModel):
    product_id: int = Field(ge=0)


class CompareIn(BaseModel):
    product_ids: list[int] = Field(min_length=2, max_length=6)


class SubstitutesIn(BaseModel):
    product_id: int = Field(ge=0)
    k: int = Field(default=3, ge=1, le=8)


class RecommendIn(BaseModel):
    kind: Literal["for_you", "bestsellers", "similar"] = "for_you"
    product_id: int | None = None
    k: int = Field(default=5, ge=1, le=12)


class EmptyIn(BaseModel):
    pass


class CartLine(BaseModel):
    product_id: int = Field(ge=0)
    qty: int = Field(default=1, ge=1, le=20)


class CartIn(BaseModel):
    items: list[CartLine] = Field(default_factory=list, max_length=20)


class ChangeLine(BaseModel):
    product_id: int = Field(ge=0)
    qty: int = Field(ge=0, le=20, description="with mode=add: how many to add; with mode=set: the new quantity "
                                              "(0 removes it)")
    mode: Literal["add", "set"] = "add"


class ChangeIn(BaseModel):
    changes: list[ChangeLine] = Field(default_factory=list, max_length=20)
    confirmation: str | None = Field(default=None, description="token from a proposal the user accepted")

    @field_validator("confirmation")
    @classmethod
    def _token(cls, v):
        if v is not None and not v.startswith("cnf-"):
            raise ValueError("not a confirmation token")
        return v


class AddIn(BaseModel):
    items: list[CartLine] = Field(default_factory=list, max_length=20)
    confirmation: str | None = Field(default=None, description="token from a proposal the user accepted")

    @field_validator("confirmation")
    @classmethod
    def _token(cls, v):
        if v is not None and not v.startswith("cnf-"):
            raise ValueError("not a confirmation token")
        return v


# ---- the toolbox --------------------------------------------------------------------------------------
class Toolbox:
    SPECS = {
        "search_products": (SearchIn, "Search the store's catalogue with QuickRank (typo/Hinglish/size aware, "
                                      "stock-aware, personalised LambdaMART). Returns in-stock products."),
        "get_product_details": (ProductIn, "Everything the catalogue knows about one product."),
        "compare_products": (CompareIn, "Side-by-side attributes for 2-6 products (price, size, unit price, "
                                        "veg, variant, stock). Nutrition is not in the data."),
        "check_store_inventory": (ProductIn, "Stock at the shopper's store and which other stores have it."),
        "find_substitutes": (SubstitutesIn, "In-stock alternatives chosen by QuickRank's substitution model."),
        "get_recommendations": (RecommendIn, "Picked for you (personal history), bestsellers, or similar items."),
        "calculate_cart": (CartIn, "Bill for the current cart, or for the cart plus the given items."),
        "propose_cart_change": (ChangeIn, "Propose a cart change: add items, set a quantity, or remove (set 0). "
                                          "Returns a confirmation token and changes nothing. With a token the user "
                                          "accepted, applies exactly that proposal. Never call with a token the user "
                                          "has not accepted."),
        "add_to_cart": (AddIn, "Older name for propose_cart_change with add-only items (kept for API clients)."),
        "get_orders": (EmptyIn, "The shopper's demo orders, newest first, with simulated tracking status. Read only."),
        "get_wishlist": (EmptyIn, "Products the shopper saved to their wishlist, with stock here. Read only."),
    }

    def __init__(self, shop: Shop, session: Session):
        self.shop, self.s = shop, session
        self._pending: dict[str, list[dict]] = {}

    # one entry point, so validation, timing and errors are uniform
    def call(self, name: str, args: dict | None = None) -> dict:
        if name not in self.SPECS:
            raise ToolError(f"unknown tool {name!r}")
        model = self.SPECS[name][0]
        try:
            parsed = model.model_validate(args or {})
        except ValidationError as e:
            raise ToolError(f"invalid arguments for {name}: {e.errors()[0]['msg']}") from e
        return getattr(self, "_" + name)(parsed)

    def schemas(self) -> list[dict]:
        """JSON schemas for an LLM planner's tool definitions."""
        return [{"name": n, "description": d, "input_schema": m.model_json_schema()} for n, (m, d) in self.SPECS.items()]

    # ---- helpers
    def _stock(self) -> np.ndarray:
        return self.shop.in_stock(self.s.store, self.s)

    def _check_pid(self, pid: int) -> int:
        if not 0 <= pid < len(self.shop.title) or self.shop.hidden[pid]:
            raise ToolError(f"there is no product {pid} in the catalogue")
        return int(pid)

    def _card(self, pid: int, why: list[str] | None = None) -> dict:
        c = self.shop.card(pid, self.s.store, self.s.cart.get(pid, 0), self.s)
        c["unit_price"] = round(self.shop.unit_price(pid), 2)
        c["unit"] = {"ml": "litre", "g": "kg"}.get(self.shop.size_unit[pid], "piece")
        c["variant"] = self.shop.p.variant.iat[pid]
        if why is not None:
            c["why"] = why
        return c

    def _reasons(self, pid: int, rank: int, query_types: set, user) -> list[str]:
        why = [f"ranked #{rank + 1} by QuickRank for this search"]
        if self.shop.type_id[pid] in query_types:
            why.append(f"matches the product type ({self.shop.type[pid]})")
        if user is not None:
            stats = self.shop.eng.stats
            if stats.u_brand_buy[user, int(self.shop.p.brand_id.iat[pid])] > 0:
                why.append(f"you have bought {self.shop.brand[pid]} before (simulated history)")
            elif stats.u_type_buy[user, self.shop.type_id[pid]] > 0:
                why.append(f"you often buy {self.shop.type[pid].lower()} (simulated history)")
        why.append(f"in stock at {self.shop.stores[self.s.store].split(',')[0]}")
        return why

    # ---- tools
    def _search_products(self, a: SearchIn) -> dict:
        t0 = time.perf_counter()
        user = self.shop.user(self.s)
        stock = self._stock()
        r = self.shop.eng.search(a.query, user, stock, 60, "ltr", "filter", None)
        ids = [int(i) for i in np.asarray(r.ids, int) if stock[int(i)] and not self.shop.hidden[int(i)]]
        rank = {pid: n for n, pid in enumerate(ids)}
        if a.type_key:
            if a.type_key not in set(self.shop.type_key):
                raise ToolError(f"unknown product type {a.type_key!r}")
            ids = [i for i in ids if self.shop.type_key[i] == a.type_key]
        if a.veg is not None:
            ids = [i for i in ids if bool(self.shop.veg[i]) == a.veg]
        over_budget = 0
        if a.max_price is not None:
            within = [i for i in ids if self.shop.price[i] <= a.max_price]
            over_budget = len(ids) - len(within)
            ids = within
        if a.sort != "relevance":
            key = {"price_asc": lambda i: self.shop.price[i], "price_desc": lambda i: -self.shop.price[i],
                   "unit_price": lambda i: self.shop.unit_price(i)}[a.sort]
            ids = sorted(ids, key=key)
        qtypes = {int(self.shop.type_id[i]) for i in [int(x) for x in np.asarray(r.ids, int)][:5]}
        hits = [self._card(i, self._reasons(i, rank[i], qtypes, user)) for i in ids[:a.k]]
        pq = r.parsed
        return {"query": a.query, "understood_as": pq.rewritten or pq.normalized, "corrections": dict(pq.corrections),
                "products": hits, "n_matches": len(ids), "over_budget_excluded": over_budget,
                "personalised_for": None if user is None else self.shop.personas[self.s.persona]["label"],
                "ms": round((time.perf_counter() - t0) * 1e3, 1)}

    def _get_product_details(self, a: ProductIn) -> dict:
        pid = self._check_pid(a.product_id)
        c = self._card(pid)
        c["not_in_data"] = ["ingredients", "nutrition", "ratings and reviews", "images", "MRP or discounts"]
        c["simulated"] = ["price", "stock", "brand"]
        return c

    def _compare_products(self, a: CompareIn) -> dict:
        ids = [self._check_pid(p) for p in dict.fromkeys(a.product_ids)]
        if len(ids) < 2:
            raise ToolError("need at least two different products to compare")
        rows = [self._card(i) for i in ids]
        cheapest = min(rows, key=lambda r: r["price"])["id"]
        same_unit = len({r["unit"] for r in rows}) == 1
        best_value = min(rows, key=lambda r: r["unit_price"])["id"] if same_unit else None
        return {"products": rows, "cheapest": cheapest, "best_unit_price": best_value,
                "attributes": ["price", "size", "unit_price", "veg", "variant", "brand", "in_stock", "left"],
                "not_in_data": ["nutrition (protein, calories...)", "ingredients", "ratings"]}

    def _check_store_inventory(self, a: ProductIn) -> dict:
        pid = self._check_pid(a.product_id)
        q = np.array([self.shop.left(self.s, pid, st) for st in range(self.shop.qty.shape[0])])
        others = [{"store_id": int(st), "store": self.shop.stores[int(st)], "left": int(q[st])}
                  for st in np.argsort(-q) if q[st] > 0 and int(st) != self.s.store][:5]
        return {"product": self._card(pid), "here": {"store": self.shop.stores[self.s.store], "left": int(q[self.s.store])},
                "other_stores": others, "note": "stock is simulated"}

    def _find_substitutes(self, a: SubstitutesIn) -> dict:
        pid = self._check_pid(a.product_id)
        stock = self._stock().copy()
        subs = [int(i) for i in self.shop.eng.substitutes(pid, stock, a.k + 3) if not self.shop.hidden[int(i)]][:a.k]
        return {"for": self._card(pid), "substitutes": [self._card(i, ["same need, in stock at this store",
                                                                       "chosen by QuickRank's substitution model"])
                                                        for i in subs]}

    def _get_recommendations(self, a: RecommendIn) -> dict:
        stock = self._stock()
        if a.kind == "for_you":
            ids = self.shop.picked_for_you(self.s, a.k)
            note = ("ranked by the personalised LambdaMART from this demo shopper's simulated history"
                    if ids else "this shopper has no history yet; try bestsellers")
        elif a.kind == "bestsellers":
            order = np.argsort(-self.shop.buys, kind="stable")
            ids = [int(i) for i in order if stock[i] and not self.shop.hidden[i]][:a.k]
            note = "most bought in the simulated purchase logs, in stock here"
        else:
            if a.product_id is None:
                raise ToolError("similar recommendations need a product_id")
            pid = self._check_pid(a.product_id)
            ids = [i["id"] for i in self.shop.product(self.s, pid)["similar"]][:a.k]
            note = f"same type as {self.shop.title[pid]}, in stock"
        return {"kind": a.kind, "products": [self._card(i) for i in ids[:a.k]], "note": note}

    def _get_orders(self, a: EmptyIn) -> dict:
        from quickrank.storefront import orders as orders_mod
        now = self.shop.clock()
        out = []
        for o in self.s.orders:
            st = orders_mod.status(o, now)
            delivered_at = st["stages"][-1]["at"]
            out.append({"id": o["id"], "total": o["total"], "store": o["store"], "status": st["key"],
                        "status_label": st["label"], "can_cancel": st["can_cancel"], "slot_kind": o["slot"]["kind"],
                        "minutes_to_delivery": max(0, round((delivered_at - now) / 60)),
                        "items": [{"product_id": it["id"], "title": it["title"], "qty": it["qty"], "price": it["price"]}
                                  for it in o["items"]]})
        return {"orders": out, "note": "demo orders; tracking is simulated"}

    def _get_wishlist(self, a: EmptyIn) -> dict:
        return {"products": [self._card(pid) for pid in self.s.wishlist if not self.shop.hidden[pid]]}

    def _bill(self, extra: list[dict]) -> dict:
        cart = dict(self.s.cart)
        for it in extra:
            cart[it["product_id"]] = cart.get(it["product_id"], 0) + it["qty"]
        probe = Session(store=self.s.store, persona=self.s.persona, cart=cart, orders=self.s.orders, coupon=self.s.coupon)
        v = self.shop.cart_view(probe)
        return {k: v[k] for k in ("count", "subtotal", "discount", "delivery_fee", "total", "to_free", "free_delivery_from",
                                  "unavailable")}

    def _calculate_cart(self, a: CartIn) -> dict:
        extra = [{"product_id": self._check_pid(i.product_id), "qty": i.qty} for i in a.items]
        return {"bill": self._bill(extra), "includes_proposed": bool(extra),
                "note": "delivery fee and threshold are simulated"}

    def _add_to_cart(self, a: AddIn) -> dict:
        r = self._propose_cart_change(ChangeIn(changes=[ChangeLine(product_id=i.product_id, qty=i.qty)
                                                        for i in a.items], confirmation=a.confirmation))
        return {**r, "status": "added"} if r["status"] == "applied" else r     # the old name's status

    def _propose_cart_change(self, a: ChangeIn) -> dict:
        if a.confirmation is None:              # proposal only: nothing changes
            if not a.changes:
                raise ToolError("nothing to change")
            stock = self._stock()
            lines, problems = [], []
            for it in a.changes:
                pid = self._check_pid(it.product_id)
                have = self.s.cart.get(pid, 0)
                target = have + it.qty if it.mode == "add" else it.qty
                if target > have and not stock[pid]:
                    problems.append(f"{self.shop.title[pid]} is out of stock here")
                    continue
                asked = target
                target = min(target, max(have, self.shop.left(self.s, pid)), 20)
                if target == have:
                    if asked > have:
                        problems.append(f"only {self.shop.left(self.s, pid)} of {self.shop.title[pid]} "
                                        f"in stock here, and you already have {have}")
                    else:
                        problems.append(f"{self.shop.title[pid]} is already {have} in your cart" if have
                                        else f"{self.shop.title[pid]} is not in your cart")
                    continue
                if target < asked:                   # capped by stock or the per-item limit: say so
                    left = self.shop.left(self.s, pid)
                    problems.append(f"only {left} of {self.shop.title[pid]} in stock here, so {target}, not {asked}"
                                    if left < min(asked, 20) else f"at most 20 of one item, so {target}, not {asked}")
                price = float(self.shop.price[pid])
                lines.append({"product_id": pid, "title": self.shop.title[pid], "price": price, "from_qty": have,
                              "to_qty": target, "qty": target - have if target > have else 0,
                              "action": "add" if have == 0 else ("remove" if target == 0 else "change"),
                              "line_total": price * max(target - have, 0)})
            if not lines:
                raise ToolError("; ".join(problems) or "nothing to change")
            token = "cnf-" + secrets.token_hex(4)
            self._pending = {token: lines}           # one live proposal at a time
            return {"status": "needs_confirmation", "confirmation": token, "lines": lines, "problems": problems,
                    "lines_total": round(sum(x["line_total"] for x in lines), 2),
                    "bill_after": self._bill_target({x["product_id"]: x["to_qty"] for x in lines})}
        lines = self._pending.pop(a.confirmation, None)
        if lines is None:
            raise ToolError("that confirmation has expired or was never issued; nothing was changed")
        added, failed = [], []
        for x in lines:
            try:
                self.shop.set_qty(self.s, x["product_id"], x["to_qty"])
                added.append(x)
            except ValueError as e:
                failed.append(f"{x['title']}: {e}")
        self._pending.clear()
        return {"status": "applied", "added": added, "failed": failed, "bill": self._bill([])}

    def _bill_target(self, target: dict) -> dict:
        cart = {**self.s.cart, **target}
        probe = Session(store=self.s.store, persona=self.s.persona, cart={k: v for k, v in cart.items() if v > 0},
                        orders=self.s.orders, coupon=self.s.coupon)
        v = self.shop.cart_view(probe)
        return {k: v[k] for k in ("count", "subtotal", "discount", "delivery_fee", "total", "to_free", "free_delivery_from",
                                  "unavailable")}

    def cancel_pending(self) -> bool:
        had = bool(self._pending)
        self._pending.clear()
        return had
