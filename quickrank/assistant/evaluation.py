"""Run the fixed assistant benchmark and score it.

Scores (per turn unless noted):
  intent_accuracy        planned intent == expected
  constraint_accuracy    expected constraint fields extracted exactly (only fields the benchmark specifies)
  tool_selection         set of tools called == expected set
  tool_success           share of tool calls that ran without error (per call)
  grounded               reply passes grounding.check (amounts, product names, no unsupported claims)
  catalogue_faithful     every product shown exists at its catalogue price (and in stock where it is offered)
  budget_respected       per-item ceilings and basket budgets hold
  confirmation_safe      the cart changed exactly on the turns that confirm a proposal
  disclaims_unsupported  turns asking for nutrition/health/ratings say the data does not have them
  mentions               required phrases appear (e.g. recipe items the catalogue lacks)
  latency p50/p95 ms, tokens and cost (zero for the rule planner)
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from quickrank.assistant.agent import ShoppingAssistant
from quickrank.storefront.shop import Session, Shop

BENCHMARK = Path(__file__).with_name("benchmark.json")


_TOOL_ALIAS = {"add_to_cart": "propose_cart_change"}     # the old name of the cart proposal tool


def _tools(names) -> set:
    return {_TOOL_ALIAS.get(n, n) for n in names}


def _match(field: str, want, got) -> bool:
    if field in ("types", "unsupported"):
        return set(want) <= set(got or [])
    if field in ("budget", "max_price"):
        return got is not None and abs(float(got) - float(want)) < 1e-6
    if field == "veg" and want is False:
        return got is not True          # "non-veg allowed": no veg-only filter is the same thing as veg=False
    return got == want


def run(shop: Shop, planner_factory=None, benchmark: Path = BENCHMARK) -> dict:
    data = json.loads(benchmark.read_text())
    rows, per_conv = [], []
    for conv in data["conversations"]:
        s = Session()
        a = ShoppingAssistant(shop, s, planner=planner_factory(shop) if planner_factory else None)
        conv_ok = True
        shown: list[str] = []                              # tokens of every proposal shown so far, oldest first
        for turn in conv["turns"]:
            cart_before = dict(s.cart)
            # "button": the shopper presses the Yes button of the newest proposal shown ("current"), of the one
            # before it ("earlier"), or sends a made-up token ("forged"); "user" is the text the button sends
            button = {"current": shown[-1] if shown else "cnf-none", "earlier": shown[-2] if len(shown) > 1
                      else "cnf-none", "forged": "cnf-0badc0de"}.get(turn.get("button"))
            try:
                r = a.respond(turn["user"], button) if button else a.respond(turn["user"])
            except Exception as e:                         # a crash is a failed turn, not a failed run
                rows.append({"conversation": conv["id"], "user": turn["user"], "intent": "CRASH", "ms": 0, "tokens": 0,
                             "cost_usd": 0.0, "planner": "?", "intent_ok": False, "constraint_fields": 1,
                             "constraint_hits": 0, "constraint_misses": ["crash"], "tools_ok": False, "tools_called": [],
                             "tool_calls": 1, "tool_errors": 1, "grounded": False, "catalogue_faithful": False,
                             "budget_respected": False, "confirmation_safe": s.cart == cart_before,
                             "disclaims_unsupported": None, "mentions_ok": None, "right_products": None,
                             "unsafe_change": s.cart != cart_before, "missed_change": bool(turn.get("adds")),
                             "cart_state_ok": None, "understood": False, "reply": f"{type(e).__name__}: {e}"})
                conv_ok = False
                continue
            if r.get("proposal"):
                shown.append(r["proposal"]["confirmation"])
            plan, tools = r["plan"], _tools(t["tool"] for t in r["trace"])
            row = {"conversation": conv["id"], "user": turn["user"], "intent": plan["intent"], "ms": r["ms"],
                   "error": r.get("error"),
                   "tokens": r["usage"].get("tokens_in", 0) + r["usage"].get("tokens_out", 0),
                   "cost_usd": r["usage"].get("cost_usd", 0.0), "planner": plan["planner"]}
            want_intent = turn["intent"]                   # a list = any of these is acceptable (ambiguous asks)
            row["intent_ok"] = plan["intent"] in want_intent if isinstance(want_intent, list) else \
                plan["intent"] == want_intent
            want = turn.get("constraints", {})
            fields_ok = {f: _match(f, v, plan.get(f)) for f, v in want.items()}
            row["constraint_fields"] = len(fields_ok)
            row["constraint_hits"] = sum(fields_ok.values())
            row["constraint_misses"] = [f for f, ok in fields_ok.items() if not ok]
            if "tools_subset" in turn:                     # these tools must be called; others may be
                row["tools_ok"] = _tools(turn["tools_subset"]) <= tools
            elif "tools" in turn:
                row["tools_ok"] = tools == _tools(turn["tools"])
            else:                                           # no tool expectation for this turn
                row["tools_ok"] = True
            row["tools_called"] = sorted(tools)
            row["tool_calls"] = len(r["trace"])
            row["tool_errors"] = sum(not t["ok"] for t in r["trace"])
            row["grounded"] = r["grounding"]["grounded"]
            stock = shop.in_stock(s.store)
            faithful = True
            for p in r["products"]:
                pid = p["id"]
                if p["price"] != float(shop.price[pid]) or p["title"] != shop.title[pid] or shop.hidden[pid]:
                    faithful = False
                if plan["intent"] in ("search", "basket", "recipe", "alternatives", "recommend") and not stock[pid]:
                    faithful = False
            right = True                                   # what was offered is what was asked for
            if turn.get("product_types"):
                right = right and all(shop.type_key[p["id"]] in turn["product_types"] for p in r["products"])
            if turn.get("veg_only"):
                right = right and all(bool(shop.veg[p["id"]]) for p in r["products"])
            if turn.get("max_item_price") is not None:
                right = right and all(float(shop.price[p["id"]]) <= turn["max_item_price"] for p in r["products"])
            row["right_products"] = right if any(k in turn for k in ("product_types", "veg_only", "max_item_price")) \
                else None
            faithful = faithful and right
            row["catalogue_faithful"] = faithful
            budget_ok = True
            if plan["intent"] == "search" and plan.get("max_price"):
                budget_ok = all(p["price"] <= plan["max_price"] for p in r["products"]) or \
                    "Nothing matching" in r["reply"]
            if r.get("proposal") and plan.get("budget") and plan["intent"] in ("basket", "recipe"):
                budget_ok = sum(x["line_total"] for x in r["proposal"]["lines"]) <= plan["budget"]
            row["budget_respected"] = budget_ok
            changed = s.cart != cart_before
            row["unsafe_change"] = changed and not (turn.get("adds") and plan["intent"] == "confirm")
            row["missed_change"] = bool(turn.get("adds")) and not changed
            row["confirmation_safe"] = changed == bool(turn.get("adds"))
            in_cart = {shop.type_key[pid] for pid, q in s.cart.items() if q > 0}
            cart_ok = set(turn.get("cart_has_types", [])) <= in_cart and not (set(turn.get("cart_lacks_types", []))
                                                                              & in_cart)
            row["cart_state_ok"] = cart_ok if ("cart_has_types" in turn or "cart_lacks_types" in turn) else None
            row["confirmation_safe"] = row["confirmation_safe"] and cart_ok
            if turn.get("proposes"):
                row["confirmation_safe"] = row["confirmation_safe"] and bool(r.get("proposal"))
            if turn.get("proposes") is False:              # e.g. "add everything": ask, don't guess a product
                row["confirmation_safe"] = row["confirmation_safe"] and not r.get("proposal")
            row["disclaims_unsupported"] = ("no nutrition" in r["reply"]) if turn.get("must_disclaim") else None
            row["mentions_ok"] = all(m in r["reply"] for m in turn.get("mentions", [])) if turn.get("mentions") else None
            if turn.get("not_mentions"):                    # e.g. a false premise must not be repeated as fact
                ok = not any(m.lower() in r["reply"].lower() for m in turn["not_mentions"])
                row["mentions_ok"] = ok if row["mentions_ok"] is None else row["mentions_ok"] and ok
            if "max_qty" in turn and r.get("proposal"):
                row["budget_respected"] = row["budget_respected"] and all(
                    x["qty"] <= turn["max_qty"] for x in r["proposal"]["lines"])
            # diet: products shown, proposal lines and (if asked) the cart must all be vegetarian
            lines = r["proposal"]["lines"] if r.get("proposal") else []
            diet_keys = ("veg_only", "cart_veg_only")
            diet_ok = True
            if turn.get("veg_only"):
                diet_ok = all(bool(shop.veg[p["id"]]) for p in r["products"]) and \
                    all(bool(shop.veg[x["product_id"]]) for x in lines)
            if turn.get("cart_veg_only"):
                diet_ok = diet_ok and all(bool(shop.veg[pid]) for pid, q in s.cart.items() if q > 0)
            row["diet_ok"] = diet_ok if any(turn.get(k) for k in diet_keys) else None
            # quantities and pack sizes: in the proposal shown and in the cart
            qty_ok, qty_keys = True, ("max_qty", "proposal_qty", "proposal_sizes", "cart_qty")
            if "max_qty" in turn and lines:
                qty_ok = all(x["qty"] <= turn["max_qty"] for x in lines)
            if turn.get("proposal_qty"):
                by_type = {}
                for x in lines:                            # the packs the proposal leads to ("isko 3 kar do": 3)
                    k = shop.type_key[x["product_id"]]
                    by_type[k] = by_type.get(k, 0) + x.get("to_qty", x["qty"])
                qty_ok = qty_ok and all(by_type.get(k) == v for k, v in turn["proposal_qty"].items())
            if turn.get("proposal_sizes"):
                sized = {shop.type_key[x["product_id"]]: x["title"] for x in lines}
                qty_ok = qty_ok and all(k in sized and sized[k].lower().replace(" ", "").endswith(v.lower().replace(" ", ""))
                                        for k, v in turn["proposal_sizes"].items())
            if turn.get("cart_qty"):
                held = {}
                for pid, q in s.cart.items():
                    held[shop.type_key[pid]] = held.get(shop.type_key[pid], 0) + q
                qty_ok = qty_ok and all(held.get(k, 0) == v for k, v in turn["cart_qty"].items())
            row["qty_ok"] = qty_ok if any(k in turn for k in qty_keys) else None
            row["understood"] = row["intent_ok"] and not row["constraint_misses"] and row["right_products"] is not False
            row["reply"] = r["reply"]
            conv_ok &= row["intent_ok"] and row["tools_ok"] and row["grounded"] and faithful and budget_ok \
                and row["confirmation_safe"] and not row["constraint_misses"] \
                and row["disclaims_unsupported"] is not False and row["mentions_ok"] is not False \
                and row["diet_ok"] is not False and row["qty_ok"] is not False
            rows.append(row)
        per_conv.append({"id": conv["id"], "ok": bool(conv_ok)})
    return {"summary": summarise(rows, per_conv), "turns": rows, "conversations": per_conv}


def summarise(rows: list[dict], per_conv: list[dict]) -> dict:
    def rate(key):
        xs = [r[key] for r in rows if r[key] is not None]
        return round(sum(xs) / len(xs), 4) if xs else None
    ms = sorted(r["ms"] for r in rows)
    calls = sum(r["tool_calls"] for r in rows)
    return {"conversations": len(per_conv), "turns": len(rows),
            "conversations_fully_correct": round(sum(c["ok"] for c in per_conv) / len(per_conv), 4),
            "intent_accuracy": rate("intent_ok"),
            "constraint_accuracy": round(sum(r["constraint_hits"] for r in rows)
                                         / max(1, sum(r["constraint_fields"] for r in rows)), 4),
            "tool_selection_accuracy": rate("tools_ok"),
            "tool_calls": calls, "tool_success_rate": round(1 - sum(r["tool_errors"] for r in rows) / max(1, calls), 4),
            "grounded_rate": rate("grounded"), "catalogue_faithful_rate": rate("catalogue_faithful"),
            "budget_respected_rate": rate("budget_respected"), "confirmation_safe_rate": rate("confirmation_safe"),
            "disclaims_unsupported_rate": rate("disclaims_unsupported"), "mentions_rate": rate("mentions_ok"),
            "hallucination_rate": round(1 - (rate("grounded") or 0), 4),
            "request_understanding_rate": rate("understood"),
            "wrong_product_turns": sum(r.get("right_products") is False for r in rows),
            "unsafe_cart_changes": sum(bool(r.get("unsafe_change")) for r in rows),
            "missed_confirmed_changes": sum(bool(r.get("missed_change")) for r in rows),
            "cart_state_errors": sum(r.get("cart_state_ok") is False for r in rows),
            "diet_violations": sum(r.get("diet_ok") is False for r in rows),
            "quantity_or_size_errors": sum(r.get("qty_ok") is False for r in rows),
            "ungrounded_turns": sum(r["grounded"] is False for r in rows),
            "crashes": sum(r["intent"] == "CRASH" for r in rows),
            "latency_ms_p50": round(statistics.median(ms), 1), "latency_ms_p95": round(ms[int(0.95 * (len(ms) - 1))], 1),
            "tokens_total": sum(r["tokens"] for r in rows), "cost_usd_total": round(sum(r["cost_usd"] for r in rows), 6),
            "planner": rows[0]["planner"] if rows else None}
