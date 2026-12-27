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


def _match(field: str, want, got) -> bool:
    if field in ("types", "unsupported"):
        return set(want) <= set(got or [])
    if field in ("budget", "max_price"):
        return got is not None and abs(float(got) - float(want)) < 1e-6
    return got == want


def run(shop: Shop, planner_factory=None, benchmark: Path = BENCHMARK) -> dict:
    data = json.loads(benchmark.read_text())
    rows, per_conv = [], []
    for conv in data["conversations"]:
        s = Session()
        a = ShoppingAssistant(shop, s, planner=planner_factory(shop) if planner_factory else None)
        conv_ok = True
        for turn in conv["turns"]:
            cart_before = dict(s.cart)
            r = a.respond(turn["user"])
            plan, tools = r["plan"], {t["tool"] for t in r["trace"]}
            row = {"conversation": conv["id"], "user": turn["user"], "intent": plan["intent"], "ms": r["ms"],
                   "tokens": r["usage"].get("tokens_in", 0) + r["usage"].get("tokens_out", 0),
                   "cost_usd": r["usage"].get("cost_usd", 0.0), "planner": plan["planner"]}
            row["intent_ok"] = plan["intent"] == turn["intent"]
            want = turn.get("constraints", {})
            fields_ok = {f: _match(f, v, plan.get(f)) for f, v in want.items()}
            row["constraint_fields"] = len(fields_ok)
            row["constraint_hits"] = sum(fields_ok.values())
            row["constraint_misses"] = [f for f, ok in fields_ok.items() if not ok]
            row["tools_ok"] = tools == set(turn.get("tools", []))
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
            row["catalogue_faithful"] = faithful
            budget_ok = True
            if plan["intent"] == "search" and plan.get("max_price"):
                budget_ok = all(p["price"] <= plan["max_price"] for p in r["products"]) or \
                    "Nothing matching" in r["reply"]
            if r.get("proposal") and plan.get("budget") and plan["intent"] in ("basket", "recipe"):
                budget_ok = sum(x["line_total"] for x in r["proposal"]["lines"]) <= plan["budget"]
            row["budget_respected"] = budget_ok
            changed = s.cart != cart_before
            row["confirmation_safe"] = changed == bool(turn.get("adds"))
            if turn.get("proposes"):
                row["confirmation_safe"] = row["confirmation_safe"] and bool(r.get("proposal"))
            row["disclaims_unsupported"] = ("no nutrition" in r["reply"]) if turn.get("must_disclaim") else None
            row["mentions_ok"] = all(m in r["reply"] for m in turn.get("mentions", [])) if turn.get("mentions") else None
            row["reply"] = r["reply"]
            conv_ok &= row["intent_ok"] and row["tools_ok"] and row["grounded"] and faithful and budget_ok \
                and row["confirmation_safe"] and row["disclaims_unsupported"] is not False and row["mentions_ok"] is not False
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
            "latency_ms_p50": round(statistics.median(ms), 1), "latency_ms_p95": round(ms[int(0.95 * (len(ms) - 1))], 1),
            "tokens_total": sum(r["tokens"] for r in rows), "cost_usd_total": round(sum(r["cost_usd"] for r in rows), 6),
            "planner": rows[0]["planner"] if rows else None}
