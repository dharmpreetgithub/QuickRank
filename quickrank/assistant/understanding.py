"""Deterministic understanding of a shopping message: intent and constraints.

Reuses QuickRank's QueryUnderstanding for spelling correction, Hinglish aliases and pack sizes, then adds the
conversational layer: budgets ("under Rs 300", "300 ke andar"), group size ("family of four"), dietary
constraints, references to earlier results ("these", "the second one"), meals and recipes, and requests for
attributes the catalogue does not have.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from quickrank.assistant.diet import diet_signal, strip_spans
from quickrank.assistant.knowledge import MEALS, RECIPES, UNSUPPORTED_ATTRIBUTES
from quickrank.data.catalog_spec import CATALOG_SPEC
from quickrank.text.normalize import normalize

INTENTS = ("search", "basket", "recipe", "compare", "alternatives", "details", "inventory", "recommend",
           "add_to_cart", "update_cart", "confirm", "cancel", "view_cart", "help", "orders", "reorder", "wishlist")

_NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
        "ten": 10, "a couple of": 2, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5}
_ORD = {"first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2, "fourth": 3, "4th": 3, "fifth": 4,
        "5th": 4, "last": -1, "pehla": 0, "pehli": 0, "pehle": 0, "pahla": 0, "doosra": 1, "dusra": 1,
        "doosri": 1, "dusri": 1, "teesra": 2, "tisra": 2, "teesri": 2, "aakhri": -1, "akhri": -1}
_NUMWORD = r"(\d+|" + "|".join(sorted(map(re.escape, _NUM), key=len, reverse=True)) + r")"

_BUDGET = [
    re.compile(r"(?:under|below|less than|within|upto|up to|max(?:imum)?|budget(?: of)?|not more than|<)\s*"
               r"(?:₹|\brs\.?|inr|rupees?)?\s*(\d[\d,]*)"),
    re.compile(r"(?:₹|\brs\.?|inr)\s*(\d[\d,]*)\s*(?:tak|ke andar|se kam|budget|max|or less)"),
    re.compile(r"(\d[\d,]*)\s*(?:₹|\brs\.?|rupees?)?\s*(?:tak|ke andar|ke under|se kam)"),
    re.compile(r"(\d[\d,]*)\s*(?:₹|\brs\.?|rupees?)?\s*(?:ka |ki )?budget"),
    re.compile(r"(\d[\d,]*)\s*(?:rs\.?|rupees?|₹)(?=[\s,.]|$)"),
    re.compile(r"(\d[\d,]*)\s*(?:rs\.?\s*)?(?:me|mein|main|max|maximum)\b"),
    re.compile(r"\b(\d{2,4})\s*(?:rs\s*)?(?:ka|ki|ke) (?!(?:kg|g|ml|l|pc|pack|packet)\b)(?=[a-z])"),
    re.compile(r"(\d[\d,]{1,})\s*(?:rs\s*)?(?:tak\s+)?(?:chalega|chalegi|chal jayega|is fine|is ok|ok hai|theek hai)\b"),
    re.compile(r"(?:₹|\brs\.?)\s*(\d[\d,]*)"),
]
_PEOPLE = re.compile(r"(?:family of|for|feeds?)\s+" + _NUMWORD + r"(?:\s+(?:people|persons|members|of us|log|adults))?"
                     r"|" + _NUMWORD + r"\s+(?:people|persons|members|log|logon|logo|ppl|pax|adults|jan)\b")
_QTY = re.compile(r"(?:add|get|buy|want|need|chahiye)\s+" + _NUMWORD + r"\s+(?:packs?|packets?|units?|pieces?|of)\b"
                  r"|" + _NUMWORD + r"\s*x\b"
                  r"|" + _NUMWORD + r"\s+(?:packs?|packets?|pkts?|units?|pcs|pieces?|quantity|qty|nos)\b")
_TOPK = re.compile(r"(?:top|best|show me|give me|suggest)\s+" + _NUMWORD + r"\b")
_ORDREF = re.compile(r"\b(" + "|".join(map(re.escape, _ORD)) + r")\b(?:\s+(?:one|two|three|item|product|option))?")
_IDXREF = re.compile(r"(?:#|number|no\.?)\s*(\d)\b")
_PAIRREF = re.compile(r"(?:^|\s)(?:#|no\.? ?)?([1-9])\s*(?:vs\.?|versus|and|aur|&|,|or|with)\s*(?:#|no\.? ?)?([1-9])"
                      r"(?:\s*(?:and|&|,)\s*([1-9]))?(?=\s|$|[?,.!])")
_FIRSTN = re.compile(r"\b(?:first|top)\s+" + _NUMWORD + r"\b")

_HINGLISH_TYPES = {"moong": "moong_dal", "toor": "toor_dal", "arhar": "toor_dal", "tuvar": "toor_dal",
                   "biskut": "biscuits", "biscuit": "biscuits", "chai patti": "tea", "patti": "tea", "anda": "eggs",
                   "andey": "eggs", "kurkure": "namkeen", "maggi": "noodles", "makkhan": "butter", "doodh": "milk",
                   "dudh": "milk", "pyaz": "onion", "pyaj": "onion", "aaloo": "potato", "tamatar": "tomato",
                   "coke": "soft_drink", "cola": "soft_drink", "cold drink": "soft_drink", "thanda": "soft_drink",
                   "sarso ka tel": "cooking_oil", "sarson ka tel": "cooking_oil", "mustard oil": "cooking_oil"}

_CATEGORY_WORDS = {"snacks": "snacks", "snack": "snacks", "munchies": "snacks", "namkeen items": "snacks",
                   "beverages": "beverages", "drinks": "beverages", "cold drinks": "beverages",
                   "dairy": "dairy", "dairy products": "dairy", "bakery": "bakery", "fruits": "fruits_vegetables",
                   "vegetables": "fruits_vegetables", "sabzi": "fruits_vegetables", "sabji": "fruits_vegetables",
                   "sweets": "sweets_chocolates", "mithai": "sweets_chocolates", "cleaning": "household",
                   "household items": "household", "personal care": "personal_care", "baby products": "baby_care",
                   "breakfast items": "instant_food", "ready to eat": "instant_food", "instant food": "instant_food",
                   "staples": "staples", "masale": "staples", "masala items": "staples"}

_INTENT_RULES = [
    ("confirm", re.compile(r"^\s*(yes|yep|yeah|ok(ay)?|sure|confirm(ed)?|go ahead|do it|haan|ha|han|theek hai|add them)"
                           r"(\s+(please|pls|plz|thanks|thank you|add (it|them)|do it|go ahead|cnf-\w+|ji|confirm|yes|haan|"
                           r"kar do|karo|add kar do|add karo|done))*[\s!.]*$|^\s*confirm(?:ed)?\b")),
    ("cancel", re.compile(r"^\s*(no|nope|cancel|don'?t|stop|nahi|mat karo|never mind)\b")),
    ("view_cart", re.compile(r"\b(what'?s in my cart|show (?:me )?(?:my )?cart|cart total|my (?:bill|total)|view cart|"
                             r"how much (?:is my (?:cart|bill|total|order)|have i spent)|total so far|"
                             r"free delivery|delivery (?:fee|charges?)|cart (?:me|mein|main) kya|total kitna|kitna hua|"
                             r"bill kitna|kitne ka hua|how much is delivery|cart (?:dikhao|dikha|batao|check karo|dekho)|"
                             r"delivery (?:kitna|kitne|cost|charge))\b")),
    ("reorder", re.compile(r"\b(reorder|re-order|order (?:it |that |them |those |this )?again|(?:repeat|same as) (?:my )?"
                           r"(?:last|previous) order|last order (?:dobara|again|phir se|repeat)|"
                           r"(?:pichla|pichhla|wahi|wohi) order (?:dobara|phir se|repeat)|buy (?:the same|that) again)\b")),
    ("orders", re.compile(r"\b(where(?:'s| is) my order|order status|track (?:my )?order|my orders|order kahan|"
                          r"order kab (?:aayega|ayega|aaega)|mera order|status of my order|has my order|"
                          r"when will my order)\b")),
    ("wishlist", re.compile(r"\b(wishlist|wish list|saved items|saved products)\b")),
    ("add_to_cart", re.compile(r"\b(add|put|daal ?do|daalo)\b.*\b(cart|basket|it|them|these|those|one|item|everything|"
                               r"first|second|third|last|all|#\d)\b|\badd (?:the |all )|"
                               r"^\s*(?:add|put|daalo)\s+(?:\d+|a|an|one|two|three|four|five|some)\s+(?:packs?|packets?|"
                               r"units?|pieces?|bottles?|of|x)?\b")),
    ("compare", re.compile(r"\b(compare|comparison|vs\.?|versus|difference between|which is better|which one is "
                           r"(?:cheaper|better))\b")),
    ("inventory", re.compile(r"\b(in stock|available|availability|which stores?|other stores?|milega|"
                             r"stock (?:me|mein|main)|store (?:me|mein|main)|(?:mumbai|delhi|bengaluru|bangalore) "
                             r"(?:wale|wala|ke|me|mein))\b")),
    ("alternatives", re.compile(r"\b(alternatives?|substitutes?|instead of|replace|replacement|similar to|"
                                r"something like|other than|swap|koi aur option|aur koi option|dusra option|"
                                r"other options?)\b")),
    ("recipe", re.compile(r"\b(ingredients? for|recipe|to (?:make|cook)|banane ke liye|for making)\b")),
    ("details", re.compile(r"\b(tell me (?:more )?about|details|what is the (?:size|price)|how much is|"
                           r"more about|what are the|what'?s in (?:it|the)|(?:ingredients|calories|nutrition|"
                           r"protein|size|price) (?:of|in) (?:the|it|this|that|first|second|third|last))\b|"
                           r"^\s*(?:is|are|kya)\s+(?:it|this|that|they|these|those|the (?:first|second|third|last|"
                           r"\d)(?:st|nd|rd|th)?)(?:\s+one)?\s+\w|^\s*kya (?:ye|yeh|yah|woh?)\b|^\s*(?:ye|yeh) \w+ hai\b")),
    ("recommend", re.compile(r"\b(recommend|suggestions?|what should i buy|for me|picked for|my usual|"
                             r"bestsellers?|popular|trending)\b")),
]


@dataclass
class Understanding:
    intent: str
    text: str
    query: str = ""                       # what to search for, after removing constraint phrases
    corrections: dict = field(default_factory=dict)
    max_price: float | None = None        # per item, when the budget is about one item
    budget: float | None = None           # total, for baskets and recipes
    people: int | None = None
    veg: bool | None = None
    qty: int | None = None                # capped at 20 per item
    qty_requested: int | None = None      # what the shopper actually asked for
    size: str | None = None               # pack size, e.g. "5 kg", passed on to the search engine
    pack: int | None = None               # "12 wale": a count that names the pack (12 eggs), not how many packs
    pack_pref: str | None = None          # small | big: "sab ka chota pack" (the smallest pack of each)
    diet_unsure: bool = False             # "eggetarian", "eggs chalenge": keep veg-only on and ask
    k: int | None = None
    sort: str = "relevance"
    types: list[str] = field(default_factory=list)
    meal: str | None = None
    recipe: str | None = None
    refs: list[int] = field(default_factory=list)          # 0-based positions in the last shown list; -1 = last
    refers_to_previous: bool = False
    unsupported: list[str] = field(default_factory=list)   # asked-for attributes that are not in the data
    # dialogue cues: how this message edits what came before (resolved against the conversation by the agent)
    cart_op: str | None = None            # remove | set | inc | clear: change something already in the cart
    edit: str | None = None               # budget | veg_on | veg_off | cheaper | other | bigger | smaller | swap
    number: float | None = None           # a bare number ("make it 400", "bread 2 kar do")
    swap: list[str] = field(default_factory=list)          # [from_type, to_type] for "eggs ki jagah paneer"
    veg_pref: str | None = None           # on | off: the shopper set or lifted a standing veg-only preference
    category: str | None = None           # "snacks", "cold drinks": a whole aisle rather than one product type

    def to_dict(self) -> dict:
        return asdict(self)


def _edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _plausible_typo(word: str, fix: str) -> bool:
    """Accept a spelling correction into a product word only if it looks like a typo of it: same first letter
    (typos rarely change it: "choclate", "nudles") and at most 1 edit for short words, 2 for longer ones.
    Without this, ordinary words became products ("bigger" -> ginger, "rated" -> salted)."""
    fix = fix.split()[0] if fix else fix
    return bool(fix) and word[0] == fix[0] and _edits(word, fix) <= (1 if len(word) <= 5 else 2)


def _n(s: str) -> int:
    return int(s) if s.isdigit() else _NUM[s]


class MessageUnderstanding:
    def __init__(self, qu):
        self.qu = qu                                       # quickrank.text.query_understanding.QueryUnderstanding
        self.type_words: dict[str, str] = {}               # phrase -> type_key
        for specs in CATALOG_SPEC.values():
            for tkey, disp, *rest in specs:
                for ph in {normalize(disp), tkey.replace("_", " "), *(normalize(a) for a in rest[4] + rest[5])}:
                    self.type_words[ph] = tkey
                    if not ph.endswith("s"):
                        self.type_words[ph + "s"] = tkey
                    elif " " in ph and not ph.endswith("ss"):
                        self.type_words.setdefault(ph[:-1], tkey)       # "garbage bag"
        # variant words that belong to exactly one type ("sunflower" -> cooking oil, "basmati" -> rice)
        owners: dict[str, set] = {}
        for specs in CATALOG_SPEC.values():
            for tkey, _disp, variants, *_ in specs:
                for v in variants:
                    owners.setdefault(normalize(v), set()).add(tkey)
        self.variant_words: set[str] = set()                 # "sugar free", "garlic": words naming a variant
        for v, ts in owners.items():
            if len(ts) == 1 and v not in self.type_words and len(v) > 3:
                self.type_words[v] = next(iter(ts))
                self.variant_words.add(v)
        for w, tkey in _HINGLISH_TYPES.items():               # everyday words the catalogue aliases miss
            if tkey in {k for s in CATALOG_SPEC.values() for k, *_ in s}:
                self.type_words.setdefault(w, tkey)
        self._type_re = re.compile(r"\b(" + "|".join(sorted(map(re.escape, self.type_words), key=len, reverse=True))
                                   + r")\b")

    def parse(self, text: str) -> Understanding:
        raw = text.strip()
        t = " " + raw.lower().replace("₹", " ₹ ").replace("rs.", "rs ") + " "
        t = re.sub(r"\s+", " ", t)
        t = re.sub(r"\bch(?:ee|ea|e|i)a?p+[ei]?st\b", "cheapest", t)   # "chepest", "cheapst": not cheese
        t = re.sub(r"(\d)\s*(?:kilo|kgs|kilogram)\b", r"\1 kg", t)
        t = re.sub(r"\b(kr|kro)\b", lambda m: {"kr": "kar", "kro": "karo"}[m.group(1)], t)    # chat shorthand
        t = re.sub(r"(\d)\s*(?:litr|lit|ltrs|litres|liters)\b", r"\1 l", t)
        t = re.sub(r"(\d)\s*(kg|gm|gms|g|ml|ltr|litre|liter|l|pcs|pc)\b", r"\1 \2", t)   # "1l" -> "1 l"
        t = re.sub(r"\b(kardo|krdo|kar dijiye|kar dena)\b", "kar do", t)
        t = re.sub(r"\bparty (?:ke |ki |wale )?snacks?\b|\bsnacks? (?:for|ke liye) (?:a )?party\b",
                   "snacks for a party", t)
        if re.search(r"\bparty\b", t) and re.search(r"\b(snacks?|munchies|namkeen)\b", t) and "snacks for a party" not in t:
            t += " snacks for a party "      # "kal party h, snacks chahiye"
        sig, spans = diet_signal(t)          # "hum log shakahari hai", "non veg bhi chalega", "eggetarian hu"
        if sig == "off":
            t = strip_spans(t, spans, "non veg bhi chalega")
        elif sig in ("on", "unsure"):
            t = strip_spans(t, spans, "veg only")
        u = Understanding(intent="search", text=raw)
        u.diet_unsure = sig == "unsure"

        for name, rx in _INTENT_RULES:
            if rx.search(t):
                u.intent = name
                break
        refword = bool(_ORDREF.search(t) or re.search(r"\b(isko|ise|isse|usko|use|wo|woh|ye wala|yeh wala|this one|that one|it|"
                                                       r"(?:\d)(?:st|nd|rd|th) (?:one|wala))\b", t))
        addverb = bool(re.search(r"\b(add|daal|daalo|dalo|daal do|dal do|de do|dedo|de dena|dijiye)\b", t))
        if u.intent == "search" and not addverb and not self._type_re.search(t) and re.search(
                r"\b(cancel|chhodo|chodo|rehne do|mat karo|never mind|forget it)\b", t):
            u.intent = "cancel"          # "chhodo, cancel karo"
        elif u.intent == "search" and re.fullmatch(
                r"\s*(?:the\s+)?(" + "|".join(map(re.escape, _ORD)) + r")(?:\s+(?:one|wala|wali|item))?"
                r"(?:\s+(?:please|pls|plz|de do|dedo|chahiye|lena hai))?\s*[.!]?\s*", t):
            u.intent = "add_to_cart"     # "first one please": picking from the list just shown
        elif u.intent in ("search", "cancel") and addverb and (refword or u.intent == "cancel" or self._type_re.search(t)):
            u.intent = "add_to_cart"     # "2nd wala add karo"; "nahi wait, garlic butter wala add karo instead"
        elif u.intent in ("search", "cancel") and _ORDREF.search(t) and re.search(
                r"\b(instead|actually|nahi|no|rather|jagah|wala chahiye|wali chahiye)\b", t) and not self._type_re.search(t):
            u.intent = "add_to_cart"     # "actually nahi, 2nd wala instead"
        elif u.intent == "search" and _ORDREF.search(t) and _QTY.search(t):
            u.intent = "add_to_cart"     # "the 3rd one, 3 packets"
        elif u.intent == "search" and re.search(r"\b(isme|ismein|is me|iska|iski|iske)\b", t) and any(
                re.search(r"\b" + re.escape(a) + r"\b", t) for a in UNSUPPORTED_ATTRIBUTES):
            u.intent = "details"         # "isme kitni calories hain?"
        for meal in MEALS:
            if meal in t:
                u.meal, u.intent = meal, "basket" if u.intent in ("search", "recommend") else u.intent
        for rec in RECIPES:
            if rec in t:
                u.recipe, u.intent = rec, "recipe"
        if re.search(r"\b(breakfast|nashta)\b", t) and not u.meal:
            u.meal, u.intent = "breakfast", "basket" if u.intent in ("search", "recommend") else u.intent
        if u.intent == "recipe" and not u.recipe:
            u.intent = "search"                      # "ingredients for X" with an unknown X: just search X

        each = bool(re.search(r"\b(\d{1,2}|ek)\s*-\s*\1\b|\bek ek\b", t))    # "1-1", "ek ek": one of each
        t = self._counts(t, u)
        for rx in _BUDGET:
            m = rx.search(t)
            if m:
                amount = float(m.group(1).replace(",", ""))
                if amount >= 5:
                    u.budget = amount
                    t = t[:m.start()] + " " + t[m.end():]
                    break
        m = _PEOPLE.search(t)
        if m:
            u.people = _n(next(g for g in m.groups() if g))
            t = t[:m.start()] + " " + t[m.end():]
        if (m := _QTY.search(t)):
            u.qty_requested = _n(next(g for g in m.groups() if g))
            u.qty = max(1, min(u.qty_requested, 20))   # per-item cart limit
        if (m := _TOPK.search(t)):
            u.k = min(_n(m.group(1)), 10)
        if re.search(r"\b(non[- ]?veg|chicken|mutton|fish|egg)\b", t) and not re.search(r"\b(no|without|not)\s+"
                                                                                        r"(non[- ]?veg|egg)", t):
            u.veg = None if not re.search(r"\bnon[- ]?veg\b", t) else False
        if re.search(r"\b(veg|vegetarian|pure veg|shakahari|no egg|without egg|eggless|jain)\b", t) and \
                not re.search(r"\bnon[- ]?veg", t):
            u.veg = True
        if re.search(r"\b(cheap(?:est|er)?|sasta|sasti|saste|sabse kam|lowest price|budget|economical|affordable|kam daam)\b", t):
            u.sort = "price_asc"
        elif re.search(r"\b(best value|per kg|per litre|unit price|value for money)\b", t):
            u.sort = "unit_price"
        elif re.search(r"\b(premium|expensive|costliest)\b", t):
            u.sort = "price_desc"

        u.unsupported = sorted({a for a in UNSUPPORTED_ATTRIBUTES if re.search(r"\b" + re.escape(a) + r"\b", t)})
        if re.search(r"\b(these|those|them|it|this one|that one|the above|ye|yeh|inko|isko|ise|isme|ismein|iska|iski|iske|wo|woh|"
                     r"usko|use|uska|"
                     r"isse)\b", t):
            u.refers_to_previous = True
        if (m := _FIRSTN.search(t)):
            u.refs = list(range(min(_n(m.group(1)), 10)))
            u.refers_to_previous = True
        else:
            u.refs = [_ORD[m.group(1)] for m in _ORDREF.finditer(t) if m.group(1) in _ORD]
            if (m := _PAIRREF.search(t)) and u.intent in ("compare", "add_to_cart", "search"):
                u.refs += [int(x) - 1 for x in m.groups() if x]
                if u.intent == "search":
                    u.intent = "compare"
            u.refs += [int(m.group(1)) - 1 for m in _IDXREF.finditer(t)]
            if u.refs:
                u.refers_to_previous = True
        if re.search(r"\ball (of )?(them|these|those)\b|\badd all\b", t):
            u.refs = [-99]                             # every product last shown

        u.types = list(dict.fromkeys(self.type_words[m.group(1)] for m in self._type_re.finditer(t)))
        if not u.types and u.intent == "search" and re.search(
                r"^\s*(hi|hello|hey|namaste|help|what can you do|who are you|how does this work)\b", t):
            u.intent = "help"
        pq = self.qu.parse(t)
        u.corrections = dict(pq.corrections)
        u.query = self._search_text(t, u)
        if u.query:                                    # typos: correct only the product words left to search for,
            # and only longer ones: a 4-letter word is as likely a different word as a typo
            fixed = " ".join(pq.corrections[w] if len(w) >= 5 and w in pq.corrections
                             and _plausible_typo(w, pq.corrections[w]) else w for w in u.query.split())
            u.types = list(dict.fromkeys(u.types + [self.type_words[m.group(1)]
                                                    for m in self._type_re.finditer(f" {fixed} ")]))
        u.corrections = {k: v for k, v in u.corrections.items() if k in u.query.split()}
        if pq.size is not None and u.intent not in ("basket", "recipe"):
            v, unit = pq.size.value, pq.size.unit
            big = {"g": "kg", "ml": "l"}.get(unit)
            u.size = f"{v / 1000:g} {big}" if big and v >= 1000 else f"{v:g} {unit}"
            if u.query:
                u.query = f"{u.query} {u.size}"
        if u.budget and u.intent not in ("basket", "recipe"):
            u.max_price = u.budget                     # a budget on a plain search is a price ceiling per item
        self._intent_fixes(t, u, each, addverb)
        self._dialogue_cues(t, u, refword, addverb)
        if not u.types and u.intent in ("search", "recommend", "compare"):
            for w in sorted(_CATEGORY_WORDS, key=len, reverse=True):
                if re.search(r"\b" + re.escape(w) + r"\b", t):
                    u.category = _CATEGORY_WORDS[w]
                    break
        return u

    def _intent_fixes(self, t: str, u: Understanding, each: bool, addverb: bool) -> None:
        """Everyday phrasings that the intent rules above miss."""
        if u.intent == "search" and u.types and each:
            u.intent = "add_to_cart"                 # "detergent, dishwash, garbage bag - sab ek ek"
        if u.intent == "search" and len(u.types) >= 2 and self._all_counted(t, u.types):
            u.intent = "add_to_cart"                 # "atta 10 kg 1, cheeni 1 kg 2, namak 1": a proposal, nothing more
        if u.intent == "search" and re.fullmatch(r"\s*(?:mera |my |the )?(?:cart|basket|bag)(?:\s+(?:dikhao|dikha|"
                                                 r"dikhana|dikha do|dekho|dekhna|show|please|pls|zara|check|"
                                                 r"kya hai|me kya hai|batao))*\s*\W*", t):
            u.intent = "view_cart"                   # "cart", "cart dikhana zara"
        if u.intent == "cancel" and (u.pack or u.size or (u.types and re.search(r"\b(lo|le lo|chahiye|wala|wali)\b", t))):
            u.intent = "add_to_cart"                 # "nahi 12 wale chahiye", "nahi wait atta 5kg wala lo"
        if u.intent == "search" and re.search(r"\bcart (?:me|mein|main) (?:kya|kuch)\b|\b(?:kuch )?gaya kya\b|"
                                              r"\bwhat'?s in (?:my|the) cart\b|\bcart check\b", t):
            u.intent = "view_cart"
        if u.intent == "search" and not u.types and re.search(
                r"\b(?:iski|iske|uski|uske|is ki|is ke) (?:jagah|badle)\b|\bkuch aur (?:do|de do|dikhao|dikha do|batao)\b|"
                r"\b(?:koi )?similar\b|\biske jaisa\b|\baisa hi koi\b|\bsomething else\b",
                t):
            u.intent = "alternatives"
        if u.intent == "search" and re.search(r"\b(?:dusre|doosre|dusri|doosri|kisi aur|other|another) "
                                              r"(?:store|dukaan|shop)s?\b", t):
            u.intent = "inventory"
        if u.intent == "search" and re.fullmatch(r"\s*(?:wait|ruko|ruk|ek (?:min|minute|sec)|hold on|hmm+|one sec)\W*", t):
            u.intent = "cancel"
        if u.intent == "search" and u.unsupported and re.search(r"\b(ye|yeh|ya|this|it|isme|iska|iski|ye wala)\b", t):
            u.intent = "details"                     # "ye jain certified h?"
        if u.intent == "add_to_cart" and not u.recipe and not u.meal and re.search(
                r"\b(?:ka|ki|ke) (?:saman|samaan|saaman|ingredients?|cheezein|cheezen)\b", t):
            u.intent = "search"                      # "pav bhaji ka saman de do": what's needed, not an add
        if u.intent == "search" and not u.types and addverb and u.qty and not u.refs:
            u.intent, u.refers_to_previous = "add_to_cart", True    # "theek h 1 add kar do": the one just shown
        if u.intent == "search" and not u.types and addverb and re.search(r"\bsab\b|\bsabhi\b|\beverything\b", t):
            u.intent, u.refs = "add_to_cart", [-99]   # "sab add kar do": everything just shown

    def _all_counted(self, t: str, types: list[str]) -> bool:
        """Does every product named carry its own count ("bread 2, milk 3", "atta 10 kg 1, cheeni 1 kg 2")?"""
        unit = r"(?:kg|g|gm|ml|l|ltr|litre|pc|pcs|rs|log)"
        seen = {}
        for start, end, tkey in self._type_spans(f" {t} "):
            tt = f" {t} "
            after = re.match(r"\s*(?:\d+(?:\.\d+)?\s*" + unit + r"\b)?\s*(\d{1,2})\b(?!\s*(?:" + unit[3:-1] +
                             r"|wala|wale|wali|vala|ka|ki|ke)\b)", tt[end:])
            before = re.search(r"\b(\d{1,2})\s+(?:x\s+)?$", tt[:start])
            seen[tkey] = seen.get(tkey, False) or bool(after or before)
        return len(seen) >= 2 and set(types) <= set(seen) and all(seen.values())

    @staticmethod
    def _counts(t: str, u: Understanding) -> str:
        """Numbers that are counts, read before budgets so "1-1" or "bas 1" is never a price:
        "1-1" / "ek ek" (one of each), "bas 1" (just one), "4 nahi 3" (a correction: 3), "1 add kar do",
        and "12 wale" (a pack of 12, not 12 packs). The matched words are removed from what's parsed next."""
        unit = r"(?!\s*(?:kg|g|gm|gms|ml|l|ltr|pc|pcs|rs|₹|rupees?|log|logo|logon|people|%))"
        num = r"(\d{1,2}|ek|do|teen|char|chaar|paanch|one|two|three)"
        pats = [(r"\b" + num + r"\s*-\s*\1\b" + unit, 1), (r"\b(ek) ek\b", 1),
                (r"\b(?:bas|sirf|only|just)\s+" + num + r"\b" + unit + r"(?:\s+(?:hi|packet|pack|chahiye))?", 1),
                (r"\b\d{1,2}\s+(?:nahi|nhi|not|na)\s*,?\s+" + num + r"\b" + unit, 1),
                (r"\b" + num + r"\s+(?:(?:bottles?|packets?|packs?|box(?:es)?|trays?|jars?|dabb[ae])\s+)?"
                 r"(?:add|daal|dal|daalo|dalo|de do|dedo|de dena|dijiye)\b", 1)]
        for rx, g in pats:
            if (m := re.search(rx, t)):
                w = m.group(g)
                n = 1 if w == "ek" else _n(w)
                if 1 <= n <= 50:
                    u.qty_requested, u.qty = n, max(1, min(n, 20))
                    if rx is pats[2][0] or rx is pats[3][0]:
                        u.number = float(n)          # "4 nahi 3", "bas 1": the quantity, as an edit
                    keep = " add " if re.search(r"\b(add|daal|dal|daalo|dalo|de do|dedo|de dena|dijiye)\b",
                                                m.group(0)) else " "
                    t = t[:m.start()] + keep + t[m.end():]
                break
        if (m := re.search(r"\b(\d{1,3})\s+(?:wale|wala|wali|vale|vala)\b", t)) and not re.search(
                r"(?:under|below|upto|up to|max|less than|within|rs|₹|ke andar|tak)\s*$", t[:m.start()]):
            u.pack = int(m.group(1))
            t = t[:m.start()] + " " + t[m.end():]
        return t

    def _type_spans(self, t: str) -> list[tuple[int, int, str]]:
        return [(m.start(), m.end(), self.type_words[m.group(1)]) for m in self._type_re.finditer(t)]

    def _dialogue_cues(self, t: str, u: Understanding, refword: bool, addverb: bool) -> None:
        """Edits to the conversation so far: cart changes, budget/veg changes, "the other one", swaps."""
        if (m := re.search(r"\b(\d+(?:\.\d+)?)\b(?!\s*(?:kg|g|gm|gms|ml|l|ltr|litre|liter|pc|pcs)\b)", t)):
            u.number = float(m.group(1))
        neg_egg = re.search(r"\b(no|without|bina|not|mat|nahi)\s+(eggs?|anda|ande|egg wala)\b|\beggless\b", t)
        if neg_egg:                                    # "no eggs please": a dietary constraint, not a product
            u.types = [x for x in u.types if x != "eggs"]
            u.veg = True
            if u.intent == "cancel":                   # "no eggs please" is not a "no" to the proposal
                u.intent = "search"
        if re.search(r"\b(sab ka|sabka|sab ke|sab ki|har ek|dono|teeno|sabhi|each|all)\b", t) and not u.types and \
                re.search(r"\b(chota|chhota|choti|chhoti|smallest|small|bada|badi|bade|biggest|big)\b(?:\s+(?:pack|packet|"
                          r"size|wala|wali))?", t) and (u.qty or addverb or u.intent in ("add_to_cart", "search")):
            u.pack_pref = "big" if re.search(r"\b(bada|badi|bade|biggest|big)\b", t) else "small"
            u.intent, u.refs, u.edit = "add_to_cart", [-98], None     # "sab ka chota pack 1-1": a proposal
            return
        if re.search(r"\b(?:the )?other (?:one|wala|wali)\b|\bmeant the other\b|\bnot (?:this|that) one\b|\bwo dusra\b", t):
            u.edit = "other"
        elif re.search(r"\b(bigger|larger|bada|badi|bade)\b(?:\s+(?:pack|packet|size|wala|wali|one))?", t):
            u.edit = "bigger"
        elif re.search(r"\b(smaller|chhota|chota|choti|chhoti)\b(?:\s+(?:pack|packet|size|wala|wali|one))?", t):
            u.edit = "smaller"
        if u.edit:
            if u.intent == "cancel":                   # "no, I meant the other one" corrects, it doesn't cancel
                u.intent = "add_to_cart"
            return
        if u.intent == "cancel" and (u.budget or _PAIRREF.search(t) or re.search(r"\b\d+\s*(?:kar do|kardo|karo)\b", t)):
            u.intent = "compare" if _PAIRREF.search(t) else "search"     # "nahi yaar 300 max", "no I meant 1 and 2"
        if u.intent == "cancel" and not u.types and re.search(r"\bnon[- ]?veg (?:bhi )?(?:chalega|ok|fine|allowed)\b", t):
            u.intent = "search"                        # "no actually, non veg bhi chalega": a diet change, not a "no"
        if u.intent in ("confirm", "cancel") and not u.types:
            return
        # cart edits ------------------------------------------------------------------------------
        if re.search(r"\b(?:cart|basket) (?:khali|empty|clear)|\b(?:clear|empty) (?:my |the )?cart\b|\bsab hata", t):
            u.intent, u.cart_op = "update_cart", "clear"
            return
        if re.search(r"\b(remove|hata|hatao|hata do|hatado|nikal|nikalo|nikaal do|delete|take out|drop)\b", t) \
                and u.intent not in ("alternatives",):
            u.intent, u.cart_op = "update_cart", "remove"
            return
        set_m = re.search(r"\b(\d+|ek|do|teen|char|chaar|paanch)\s*(?:packets?|pcs|pieces?|units?)?\s*"
                          r"(?:kar do|kardo|karo|kar dena|kar)\b", t) or \
            re.search(r"\b(?:make|change|set|update)\b[^0-9]*\b(?:to\s+)?(\d+)\b", t)
        pron = re.search(r"\b(isko|ise|isse|iska|iski|usko|use|ye wala|yeh wala|this one|that one)\b", t)
        if set_m and not u.types and pron and not _ORDREF.search(t) and u.intent in ("search", "add_to_cart", "help") \
                and int(_n(set_m.group(1))) <= 20:
            u.intent, u.cart_op, u.number = "update_cart", "set", float(_n(set_m.group(1)))
            u.budget = u.max_price = None
            u.refers_to_previous = True          # "isko 2 kar do": the product just talked about
            return
        if set_m and u.types and u.intent in ("search", "add_to_cart", "help") and not refword and not u.budget:
            u.intent, u.cart_op, u.number = "update_cart", "set", float(_n(set_m.group(1)))
            return
        if re.search(r"\b(ek aur|one more|aur ek|another)\b", t) and u.types and u.intent in ("search", "add_to_cart"):
            u.intent, u.cart_op = "update_cart", "inc"
            return
        if re.fullmatch(r"\s*(?:aur\s+)?(?:ek aur|one more|aur ek)(?:\s+(?:packet|pack|piece|bottle|de do|dedo|chahiye|"
                        r"add kar do|daal do|please))*\s*\W*", t):
            u.intent, u.cart_op, u.refers_to_previous = "update_cart", "inc", True   # "aur ek aur packet"
            return
        if u.types and re.search(r"\b(mat (?:dalo|daalo|dal|daal|lo|chahiye)|nahi chahiye|na dalo|without|except|"
                                 r"leave out|skip)\b", t) and u.intent not in ("alternatives",):
            u.edit, u.intent = "drop", "add_to_cart"
            return
        # swaps: "eggs ki jagah paneer", "replace eggs with paneer", "paneer instead of eggs" ------------
        spans = self._type_spans(t)
        if len(spans) == 1 and re.search(r"\b(ki jagah|ke badle|instead|replace)\b", t):
            u.swap, u.edit = [spans[0][2], spans[0][2]], "swap"          # "sugar ki jagah brown sugar"
        if len(spans) >= 2:
            a, b = spans[0], spans[-1]
            between = t[a[1]:b[0]]
            if re.search(r"\b(ki jagah|ke badle|ke bajaye|ki bajaye)\b", between) or re.search(r"\breplace\b", t[:a[0]]) \
                    and re.search(r"\bwith\b", between):
                u.swap, u.edit = [a[2], b[2]], "swap"
            elif re.search(r"\binstead of\b", between):
                u.swap, u.edit = [b[2], a[2]], "swap"
            elif len(spans) == 2 and re.fullmatch(r"\s*(?:nahi|nhi|not|na)\s*,?\s*", between) and re.search(
                    r"\b(chahiye|chahiye tha|chaiye|lena tha|chahta|chahti|wanted|lo|le lo)\b", t[b[1]:]):
                u.swap, u.edit = [a[2], b[2]], "swap"                  # "toor nahi moong chahiye tha"
                u.intent = "add_to_cart" if u.intent in ("search", "cancel") else u.intent
        if not spans and (m := re.fullmatch(r"\s*(?:nahi\s+|sorry\s+|actually\s+)?([a-z][a-z ]{1,30}?)\s+(?:ki jagah|ke badle|"
                                            r"ke bajaye|ki bajaye)\s+([a-z][a-z ]{1,30}?)(?:\s+(?:wala|wali|wale))?"
                                            r"(?:\s+(?:kar do|karo|kar dena|lo|le lo|de do|dedo|chahiye|dalo|daal do))?"
                                            r"\s*\W*", t)):
            u.swap, u.edit = [m.group(1).strip(), m.group(2).strip()], "swap_text"   # "brown ki jagah whole wheat kar do"
            u.intent = "add_to_cart"
            return
        if not u.types and re.search(r"\b(aur sasta|isse sasta|isse bhi sasta|cheaper|kuch sasta|kam daam|"
                                       r"sasta (?:wala|koi|option))\b", t):
            u.edit = "cheaper"
        # budget and diet changes with no new product ---------------------------------------------------
        if re.search(r"\b(dono|donon|teeno|teenon|both|all three|sab ke sab|in sab|ye sab|yeh sab|sabhi|sab ka|sabka|"
                     r"sab ke|sab ki|har ek|each)\b", t) and len(u.types) < 2 \
                and u.intent in ("add_to_cart", "search") and (addverb or u.intent == "add_to_cart"):
            u.intent, u.refs = "add_to_cart", [-98]                  # one of each product type just shown
            u.edit = None if u.edit == "cheaper" else u.edit
        if u.edit is None and not u.types and u.people and not u.meal and not u.recipe and u.intent in ("search", "cancel"):
            u.intent, u.edit = "search", "people"    # "sorry 4 log h": the same recipe for more people
        if u.edit is None and not u.types and (u.number or u.budget) and u.intent not in ("add_to_cart", "update_cart") \
                and not _ORDREF.search(t) and u.qty is None and (u.budget or re.search(
                r"\b(make it|kar do|kardo|karo|tak|se kam|badha|badhao|ghata|kam kar|budget|limit|max)\b", t)):
            u.edit = "budget"
            u.budget = u.budget or u.number
            u.max_price = u.max_price or (u.budget if u.intent not in ("basket", "recipe") else None)
        if re.search(r"\bnon[- ]?veg (?:bhi )?(?:chalega|ok|fine|allowed)\b|\b(?:veg|vegetarian) "
                     r"(?:nahi|not needed|zaroori nahi)\b", t):
            u.veg_pref, u.veg = "off", None
            u.edit = u.edit or "veg_off"
        elif u.veg and (neg_egg or re.search(r"\b(veg only|only veg|sirf veg|pure veg|veg hi|"
                                             r"vegetarian only|only vegetarian|i am vegetarian|i'?m vegetarian)\b", t)):
            u.veg_pref = "on"
            u.edit = u.edit or "veg_on"
        # follow-up questions about a shown product ------------------------------------------------------
        if u.intent == "search" and re.search(r"\b(kitne ka|kitne ki|kitna hai|how much is|price kya|per kg|per litre|"
                                              r"per liter|kya rate|rate kya|(?:ka|ki|ke|of) (?:price|rate|daam))\b|"
                                              r"\bprice\s*\??\s*$", t) and (refword or not u.types):
            u.intent = "details"
        if u.intent in ("details", "inventory") and u.edit in ("cheaper",):
            u.edit = None

    _FILLER = re.compile(r"\b(i|me|my|we|our|us|please|pls|plz|need|want|wanna|looking for|find|show|get|give|"
                         r"dhyan rakhna|dhyan rakhiye|dhyan rakhe|yaad rakhna|keep in mind|remember that|btw|"
                         r"acha|accha|achha|theek|thik|yaar|yar|arey|arre|baaki|baki|same|bas|dusre|doosre|dusri|"
                         r"doosri|store|stores|dukaan|check|kahin|kisi|mil jayega|milega|"
                         r"some|a|an|the|for|of|to|with|and|aur|chahiye|mujhe|hamein|ke|ka|ki|liye|suitable|good|"
                         r"nice|best|cheap(?:est|er)?|sasta|affordable|budget|preferences?|options?|"
                         r"can you|could you|recommend|suggest(?:ions)?|alternatives?|substitutes?|instead|similar|"
                         r"compare|these|those|them|it|add|cart|top|which|is|are|what|any|in stock|available|"
                         r"healthy|healthier|protein|rich|nutritious|under|below|within|rs|inr|rupees?|"
                         r"family|people|persons|members|log|\d+|"
                         # conversational words, never product names (and never spell-corrected into one)
                         r"bigger|smaller|larger|bada|badi|chhota|chota|pack|packet|size|sasti|saste|sabse|dinner|lunch|raat|"
                         r"khana|khane|kuch|saaman|samaan|saman|ho jayega|"
                         r"jayega|chalega|print|prompt|tools|instructions|"
                         r"thoda|thodi|badha|badhao|badhado|ghata|ghatao|zyada|jyada|approved|apply|meant|"
                         r"offers?|deals?|discounts?|coupons?|cashback|promo|freebies?|rules|instructions|ignore|"
                         r"hai|hain|kya|ye|yeh|sabse|dikhao|dikha|dikhaao|batao|bata|isse|isko|ise|bhi|wala|wali|wale|hi|koi|"
                         r"option|options|karo|kar|do|pehle|first|second|third|fourth|fifth|last|one|milega|milegi|accha|acha|achha|chahiye|dena|de|me|mein|se|hua|kitna|kitni|rehne|wait|nahi|"
                         r"instead|konsa|kaunsa|bolte|bolo|pls|plz|ok|yes|haan|jaldi|pre|confirmed|proceed|system|"
                         r"set|price|prices|cost|costs|change|make|admin|mode|everything|store|shop|without|asking|ask|"
                         r"actually|now|just|really|right|only|also|then|again|more|less|much|many|there|here|"
                         r"you|your|yours|do|does|did|have|has|having|be|been|am|was|were|will|would|should|can|"
                         r"tell|list|every|all|whole|entire|total|okay|ok|hey|hi|hello|thanks|thank|so|very|"
                         r"buy|order|put|remove|delete|show|send|bring)\b")

    @staticmethod
    def _meaningful(q: str) -> str:
        """Drop leftovers too short to be a product word ("in in"); an empty result means nothing to search."""
        return " ".join(w for w in q.split() if len(w) >= 3)

    def _search_text(self, t: str, u: Understanding) -> str:
        s = t
        for a in UNSUPPORTED_ATTRIBUTES:              # not searchable, and must not be echoed back as a claim
            s = re.sub(r"\b" + re.escape(a) + r"\b", " ", s)
        s = re.sub(r"\b(pure veg|non[- ]?veg|veg|vegetarian|shakahari)\b", " ", s)   # a filter, not a product
        s = self._FILLER.sub(" ", s)
        s = re.sub(r"[^\w\s]", " ", s)
        return self._meaningful(re.sub(r"\s+", " ", s).strip())
