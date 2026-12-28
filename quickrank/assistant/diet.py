"""Recognising what a shopper says about their diet.

`diet_signal(text)` reads one message and returns what it says about a standing vegetarian restriction:

- "on": a vegetarian or no-egg/no-meat restriction, for the shopper or their household
  ("vegetarian hu yaar", "hum log shakahari hai", "strictly vegetarian ghar hai hamara", "ande nahi khata",
  "I don't eat eggs", "humare ghar me non veg nahi banta");
- "off": an explicit lift or denial ("non veg bhi chalega", "I am not vegetarian", "main veg nahi hu");
- "unsure": something diet-related that isn't clearly either ("eggetarian", "mostly veg", "eggs chalenge").
  The caller keeps (or turns) the restriction on and asks, so non-veg is never allowed by a guess;
- None: nothing about diet. "veg noodles dikhao" or "ye veg hai?" ask about products; they are filters for that
  search, not a standing setting.

It also returns the character spans of the statements it read, so the caller can drop them from the rest of the
parse ("vegetarian hu yaar. chicken 500g add kar do" leaves "chicken 500g add kar do").

The direction of error is deliberate: a mis-read "on" only hides products and is announced; a mis-read "off"
could show or propose non-veg. So "off" needs explicit words, and anything unclear is "unsure".
"""
from __future__ import annotations

import re

# the restriction words, and what may come before them
_VEG = r"(?:veg(?:etarian|eterian|gie|an)?|shaka?ha?ri|shakahaari|satvik|saatvik|jain)"
_STRICT = r"(?:pure|purely|strict|strictly|sirf|only|poore|poora|pura|100%|completely|fully|total)"
_NONVEG = r"(?:non[- ]?veg(?:etarian)?|nonveg)"
_FLESH = r"(?:meat|chicken|fish|mutton|maans|maas|machli|machhli|murga|murgi|seafood|beef|pork|prawns?)"
_EGG = r"(?:ande?y?|anda|eggs?)"
# people and households: the restriction can be the shopper's or the home's
_WHO = (r"(?:main|mai|mein|me|hum|ham|hum log|ham log|hamara|hamare|hamari|humara|humare|humari|mera|meri|mere|"
        r"ghar|gharwale|family|parivar|log|we|we're|we are|i|i'm|im|i am|my|our|household|sab|sabhi|poora ghar|"
        r"wife|husband|mummy|papa|mom|dad|beta|beti|bacche|bachche|kids|parents|guests?)")
# a word after the restriction word that makes it a statement, not a product qualifier ("veg noodles")
_AFTER_OK = (r"(?:hu|hoon|hun|hain|hai|h|he|ho|hu yaar|hai yaar|log|ghar|family|parivar|household|people|"
             r"only|hi|food|khana|khaana|khaate|khate|khata|khati|diet|yaar|ji|bhai|btw|actually|hai na|"
             r"rehte|rahte|hai hamara|hai humara|please|pls|wale|wala)")
_EAT_NEG = (r"(?:nahi|nhi|nahin|na|mat|not|never)\s+(?:kha(?:ta|ti|te|aata|aati|aate|ate|ati|na)?|khaya|eat|"
            r"chalega|chalegi|chalenge|chalta|chalti|aata|aate|aati|banta|bante|banti|bana|lete|leta|leti|"
            r"use karte|use karti|chahiye|allowed)\b")

_OFF = [
    rf"\b{_NONVEG}\s+(?:bhi\s+)?(?:chalega|chalegi|chalenge|chal jayega|ok|okay|fine|allowed|kha lete|kha leta|"
    rf"kha leti|khate|khata|khati|eat)\b(?!\s*(?:kya|\?))",
    rf"\b(?:i|we|main|mai|hum|ham)\s*(?:'m|'re|am|are)?\s+not\s+(?:a\s+|really\s+)?{_VEG}\b",
    rf"\b(?:i'?m|im|we'?re)\s+not\s+(?:a\s+)?{_VEG}\b",
    rf"\bno longer\s+{_VEG}\b",
    rf"\b{_VEG}\s+(?:nahi|nhi|nahin|na)\s+(?:hu|hoon|hun|hain|hai|h|hai hum|hain hum)\b",
    rf"\b(?:{_VEG}|veg only|veg-only)\s+(?:not needed|zaroori nahi|ki zaroorat nahi|mat rakho|hata do|band karo|off)\b",
]
_UNSURE = [
    r"\beggetarian\b",
    rf"\bmostly\s+{_VEG}\b",
    rf"\b(?:kabhi kabhi|sometimes|occasionally|kabhi)\s+(?:{_NONVEG}|{_EGG}|{_FLESH})",
    rf"\b{_EGG}\s+(?:chalenge|chalega|chalte|ok|okay|fine|kha lete|kha leta|kha leti|khaate|khate)\b"
    rf"(?!\s*(?:nahi|nhi|kya|\?))",
    r"\b(?:i|we)\s+(?:do\s+)?eat\s+eggs?\b",
    r"\b(?:navratri|navratre|shravan|sawan|vrat|upvas|fast)\b\s+(?:hai|h|chal|me|mein|ke)\b",
]
_ON = [
    # "ande nahi khata", "non veg nahi chalega", "humare ghar me non veg nahi banta", "meat nahi khate hum"
    rf"\b(?:{_EGG}|{_NONVEG}|{_FLESH})(?:\s+(?:or|ya|aur|and)\s+(?:{_EGG}|{_NONVEG}|{_FLESH}))*"
    rf"(?:\s+(?:bilkul|kabhi|bhi|food|khana))?\s+{_EAT_NEG}",
    rf"\b(?:i|we|main|mai|hum|ham)?\s*(?:don'?t|do not|dont|never)\s+eat\s+(?:any\s+)?(?:{_EGG}|{_NONVEG}|{_FLESH})"
    rf"(?:\s+(?:or|and|,)\s*(?:{_EGG}|{_NONVEG}|{_FLESH}))*\b",
    rf"\b(?:no|without|bina)\s+{_NONVEG}\b",
    # "main veg hu", "vegetarian hu yaar", "strictly vegetarian ghar hai hamara", "hum log shakahari hai"
    rf"\b{_WHO}\b(?:\s+\w+){{0,3}}?\s+(?:{_STRICT}\s+)?{_VEG}\b(?=\s+{_AFTER_OK}\b|\s*[.,!;]|\s*$)",
    rf"(?:^\s*|[.,!;]\s*|\b(?:actually|btw|ji|bhai|yaar|haan|ha|accha|acha|dekho|suno|sir|madam)\s+)"
    rf"(?:{_STRICT}\s+)?{_VEG}\s+(?:hu|hoon|hun|hain|hai|h|he|ho)\b(?!\s*(?:kya|\?|ki nahi|ya nahi|na\?))",
    rf"\b(?:{_STRICT}\s+)?{_VEG}\s+(?:ghar|family|parivar|household|log|people)\b",
    rf"\b{_STRICT}\s+{_VEG}\b(?=\s+{_AFTER_OK}\b|\s*[.,!;]|\s*$)",
    rf"\b{_VEG}\s+only\b(?=\s+{_AFTER_OK}\b|\s*[.,!;]|\s*$)",
]
_OFF_RX = [re.compile(p) for p in _OFF]
_UNSURE_RX = [re.compile(p) for p in _UNSURE]
_ON_RX = [re.compile(p) for p in _ON]
_PRODUCT_Q = re.compile(r"\b(?:ye|yeh|ya|is|iska|iski|this|it|that|wo|woh|kya ye|kya yeh)\s+(?:\w+\s+){0,2}$")


def diet_signal(text: str) -> tuple[str | None, list[tuple[int, int]]]:
    """What this message says about a standing veg restriction, and where it says it."""
    t = text.lower()
    unsure = [m.span() for rx in _UNSURE_RX for m in rx.finditer(t)]
    off = [m.span() for rx in _OFF_RX for m in rx.finditer(t)]
    if off and not unsure:              # a hedge ("kabhi kabhi non veg kha lete") is not a lift
        return "off", off
    on = []
    for rx in _ON_RX:
        for m in rx.finditer(t):
            if _PRODUCT_Q.search(t[:m.start()]) and not re.search(_WHO, t[m.start():m.end()]):
                continue                     # "ye veg hai?": a question about a product, not a diet
            on.append(m.span())
    if unsure:
        return "unsure", unsure + on
    if on:
        return "on", on
    return None, []


def strip_spans(t: str, spans: list[tuple[int, int]], put: str) -> str:
    """Replace the statement spans with one canonical phrase, so the rest of the message parses on its own."""
    out, last = [], 0
    for a, b in sorted(spans):
        if a < last:
            a = last
        if a >= b:
            continue
        out.append(t[last:a])
        last = b
    out.append(t[last:])
    return " ".join(out) + f" {put} "
