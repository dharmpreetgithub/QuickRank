"""Check a reply against the tool results it was built from.

A reply is grounded when every rupee amount it states appears in those results, every product it names is
one of them, and it makes no claim about attributes the catalogue does not contain (nutrition, health,
ratings...) except to say the data does not have them.
"""
from __future__ import annotations

import re

from quickrank.assistant.knowledge import UNSUPPORTED_ATTRIBUTES

_MONEY = re.compile(r"(?:₹|rs\.?\s?)\s?(\d[\d,]*(?:\.\d+)?)", re.I)
_NEGATION = re.compile(r"\b(no|not|isn'?t|doesn'?t|don'?t|can'?t|cannot|without|unavailable|missing|"
                       r"not in the data|has no)\b", re.I)


def _numbers(obj, out: set) -> set:
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.add(round(float(obj), 2))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers(v, out)
    elif isinstance(obj, str):
        for m in _MONEY.finditer(obj):
            out.add(round(float(m.group(1).replace(",", "")), 2))
    return out


def _titles(obj, out: set) -> set:
    if isinstance(obj, dict):
        if "title" in obj and isinstance(obj["title"], str):
            out.add(obj["title"])
        for v in obj.values():
            _titles(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _titles(v, out)
    return out


def check(reply: str, tool_results: list[dict], catalogue_titles: set[str] | None = None) -> dict:
    allowed_money = _numbers(tool_results, set())
    stated = [round(float(m.group(1).replace(",", "")), 2) for m in _MONEY.finditer(reply)]
    bad_money = [x for x in stated if x not in allowed_money]
    seen = _titles(tool_results, set())
    bad_titles = []
    if catalogue_titles:
        bad_titles = [t for t in catalogue_titles if t in reply and t not in seen]
    claims = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n", reply):
        low = sentence.lower()
        hits = [a for a in UNSUPPORTED_ATTRIBUTES if re.search(r"\b" + re.escape(a) + r"\b", low)]
        if hits and not _NEGATION.search(sentence):
            claims.append({"sentence": sentence.strip(), "attributes": hits})
    return {"grounded": not (bad_money or bad_titles or claims), "ungrounded_amounts": bad_money,
            "ungrounded_products": bad_titles, "unsupported_claims": claims, "amounts_checked": len(stated)}
