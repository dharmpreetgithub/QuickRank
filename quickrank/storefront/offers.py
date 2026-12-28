"""Simulated offers for the demo storefront.

These are rule-based demo coupons, written for this project. They are not real promotions and no retailer
offers them; the UI labels them "simulated". Each one has a plain rule that the bill applies exactly:

* a minimum spend on the eligible items (all items, or one category),
* a flat amount or a percentage with a cap,
* optionally, only on the visitor's first demo order.

There are no per-product discounts and no "MRP" strike-through prices: the catalogue has no MRP data, so a
product-level discount would be an invented number.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Offer:
    code: str
    title: str
    rule: str
    min_spend: float                 # on the eligible items
    kind: str                        # "flat" or "pct"
    value: float
    cap: float | None = None         # most a "pct" offer can take off
    category: str | None = None      # only items of this category count, and only they are discounted
    first_order_only: bool = False


OFFERS: tuple[Offer, ...] = (
    Offer("WELCOME50", "₹50 off your first demo order", "On your first demo order of ₹249 or more.",
          249.0, "flat", 50.0, first_order_only=True),
    Offer("SAVE10", "10% off, up to ₹75", "On orders of ₹499 or more.", 499.0, "pct", 10.0, cap=75.0),
    Offer("FRESH15", "15% off fruits & vegetables, up to ₹40",
          "When the fruits & vegetables in your cart add up to ₹149 or more.",
          149.0, "pct", 15.0, cap=40.0, category="fruits_vegetables"),
)
BY_CODE = {o.code: o for o in OFFERS}


def evaluate(offer: Offer, lines: list[tuple[str, float]], orders_placed: int) -> dict:
    """What `offer` takes off a cart. `lines` are (category, line_total) of the items that will be delivered.

    Returns eligible (bool), discount (rounded to the rupee, never more than the eligible amount), how much more
    the visitor would need to spend (`short`), and a one-line reason when it does not apply."""
    base = sum(t for c, t in lines if offer.category is None or c == offer.category)
    out = {"code": offer.code, "title": offer.title, "rule": offer.rule, "eligible": False, "discount": 0.0,
           "short": 0.0, "reason": ""}
    if offer.first_order_only and orders_placed > 0:
        out["reason"] = "only on your first demo order"
        return out
    if base < offer.min_spend:
        out["short"] = round(offer.min_spend - base, 2)
        what = "fruits & vegetables" if offer.category == "fruits_vegetables" else "items"
        out["reason"] = f"add ₹{out['short']:g} more of {what} to use this"
        return out
    d = offer.value if offer.kind == "flat" else base * offer.value / 100.0
    if offer.cap is not None:
        d = min(d, offer.cap)
    out["discount"] = float(round(min(d, base)))
    out["eligible"] = out["discount"] > 0
    return out


def evaluate_all(lines: list[tuple[str, float]], orders_placed: int) -> list[dict]:
    return [evaluate(o, lines, orders_placed) for o in OFFERS]
