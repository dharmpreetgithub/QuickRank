"""Query understanding: normalise -> spell-correct -> Hinglish rewrite -> parse structure.

Only *observable* resources are used: the catalog itself, a curated synonym
lexicon (the kind every grocery search team maintains), and category phrases.
Unseen spelling variants have to be recovered by the spell corrector or by the
learned query classifier downstream.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from quickrank.data.catalog_spec import CATALOG_SPEC, CATEGORY_QUERIES
from quickrank.text.normalize import Size, extract_size, normalize, stem
from quickrank.text.spell import SpellCorrector


@dataclass
class ParsedQuery:
    raw: str
    normalized: str
    corrected: str
    rewritten: str
    tokens: list[str]
    size: Size | None = None
    brand_ids: list[int] = field(default_factory=list)
    category_id: int | None = None
    type_hints: list[str] = field(default_factory=list)
    corrections: dict[str, str] = field(default_factory=dict)

    def cache_key(self) -> str:
        return self.rewritten + (f"|{self.size.value}{self.size.unit}" if self.size else "")


class QueryUnderstanding:
    def __init__(self, products: pd.DataFrame, categories: list[str], spell: bool = True):
        self.categories = categories
        self.spell = spell
        # ---- synonym lexicon: alias phrase -> canonical type display text
        self.alias: dict[tuple[str, ...], tuple[str, str]] = {}
        for c, entries in CATALOG_SPEC.items():
            for (tkey, disp, *_rest) in entries:
                aliases_seen = _rest[4]
                for a in aliases_seen:
                    self.alias[tuple(normalize(a).split())] = (tkey, normalize(disp))
        self.cat_phrase: dict[tuple[str, ...], int] = {}
        for c, phrases in CATEGORY_QUERIES.items():
            for ph in phrases:
                self.cat_phrase[tuple(normalize(ph).split())] = categories.index(c)
        self.max_phrase = max(len(k) for k in list(self.alias) + list(self.cat_phrase))
        # ---- brand dictionary from the catalog
        self.brand_lookup = {b.lower(): int(i) for b, i in
                             products[["brand", "brand_id"]].drop_duplicates().itertuples(index=False)}
        # ---- vocabulary for spell correction (unstemmed surface forms)
        freq: Counter = Counter()
        for t in products.title.values:
            freq.update(normalize(t).split())
        for k in list(self.alias) + list(self.cat_phrase):
            for w in k:
                freq[w] += 50
        self.speller = SpellCorrector({w: n for w, n in freq.items() if not w.replace(".", "").isdigit()})

    def parse(self, raw: str) -> ParsedQuery:
        norm = normalize(raw)
        size, rest = extract_size(norm)
        toks = rest.split()
        corrections = {}
        fixed = []
        for t in toks:
            c = self.speller.correct(t) if self.spell else t
            if c != t:
                corrections[t] = c
            fixed.append(c)
        corrected = " ".join(fixed)
        # ---- longest-match phrase rewriting (Hinglish -> catalog vocabulary)
        out: list[str] = []
        type_hints: list[str] = []
        cat_id = None
        i = 0
        while i < len(fixed):
            matched = False
            for L in range(min(self.max_phrase, len(fixed) - i), 0, -1):
                key = tuple(fixed[i:i + L])
                if key in self.alias:
                    tkey, disp = self.alias[key]
                    type_hints.append(tkey)
                    out.extend(disp.split())
                    i += L
                    matched = True
                    break
                if key in self.cat_phrase:
                    cat_id = self.cat_phrase[key]
                    out.extend(key)
                    i += L
                    matched = True
                    break
            if not matched:
                out.append(fixed[i])
                i += 1
        brand_ids = [self.brand_lookup[w] for w in out if w in self.brand_lookup]
        rewritten = " ".join(out)
        tokens = [stem(t) for t in out if t != "&"]
        return ParsedQuery(raw=raw, normalized=norm, corrected=corrected, rewritten=rewritten, tokens=tokens,
                           size=size, brand_ids=brand_ids, category_id=cat_id, type_hints=type_hints,
                           corrections=corrections)
