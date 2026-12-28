"""Simulated order lifecycle for the demo storefront: delivery slots, demo addresses and order tracking.

Nothing here talks to a store, a courier or a payment provider. Tracking is a deterministic timeline computed
from the time the demo order was placed (or the scheduled slot it was booked for), so it moves forward on the
clock and looks the same after a reload; every view of it is labelled simulated.
"""
from __future__ import annotations

import math

# Minutes after dispatch starts (express: the moment of ordering; scheduled: before the slot opens).
EXPRESS_STAGES = (("placed", "Order placed", 0), ("packed", "Packed at the dark store", 2),
                  ("out", "Out for delivery", 5), ("delivered", "Delivered", 10))
SLOT_HOURS = 3                 # scheduled slots offered: the next three whole hours after the next one
SLOT_LEN_MIN = 60
CANCEL_BEFORE = "out"          # an order can be cancelled until it is out for delivery
MAX_ORDERS = 10                # order history kept per visitor


def slots(now: float, delivery_minutes: int) -> list[dict]:
    """Delivery options open at `now` (epoch seconds): express, then hourly windows starting at least an hour
    away. Labels are built in the browser from the epochs, in the visitor's own time zone."""
    out = [{"id": "express", "kind": "express", "start": now, "end": now + delivery_minutes * 60,
            "label": f"Express · ~{delivery_minutes} min"}]
    first = math.ceil(now / 3600.0) * 3600 + 3600
    for h in range(SLOT_HOURS):
        st = first + h * 3600
        out.append({"id": f"s{int(st)}", "kind": "scheduled", "start": float(st), "end": float(st + SLOT_LEN_MIN * 60),
                    "label": "Scheduled"})
    return out


def addresses(city: str) -> list[dict]:
    """Two fixed demo addresses in the store's city. The demo never asks for a real address."""
    return [{"id": 0, "label": "Home", "line": f"Demo Residency, Flat 12, {city}"},
            {"id": 1, "label": "Work", "line": f"Demo Tech Park, Tower B, {city}"}]


def stage_times(order: dict) -> list[dict]:
    """The tracking timeline of an order: each stage with the epoch it is reached."""
    slot = order["slot"]
    if slot["kind"] == "express":
        base = order["placed_at"]
        return [{"key": k, "label": lab, "at": base + m * 60} for k, lab, m in EXPRESS_STAGES]
    start = slot["start"]                  # scheduled: packed 20 min, dispatched 10 min before the slot opens
    return [{"key": "placed", "label": "Order placed", "at": order["placed_at"]},
            {"key": "packed", "label": "Packed at the dark store", "at": max(order["placed_at"], start - 20 * 60)},
            {"key": "out", "label": "Out for delivery", "at": max(order["placed_at"], start - 10 * 60)},
            {"key": "delivered", "label": "Delivered", "at": start + 15 * 60}]


def status(order: dict, now: float) -> dict:
    """Where an order is at `now`: the stage reached, whether it can still be cancelled, and the timeline."""
    times = stage_times(order)
    if order.get("cancelled_at"):
        return {"key": "cancelled", "label": "Cancelled", "can_cancel": False, "stages": times,
                "cancelled_at": order["cancelled_at"]}
    reached = [t for t in times if t["at"] <= now]
    cur = reached[-1] if reached else times[0]
    out_at = next(t["at"] for t in times if t["key"] == CANCEL_BEFORE)
    return {"key": cur["key"], "label": cur["label"], "can_cancel": now < out_at, "stages": times}
