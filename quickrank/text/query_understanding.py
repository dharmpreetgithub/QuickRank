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


# Romanised Hindi has no fixed spelling: the same word is written with long or short vowels (doodh / dudh,
# jeera / jira, aloo / alu), ai or e (besan / baisan), w or v, ph or f, with or without an aspirating h
# (doodh / dood). These are general romanisation variants, not a list of words: a token the catalogue
# vocabulary doesn't know is rewritten with up to two of them, and kept only if that gives a known word.
ROMAN_SUBS = (("oo", "u"), ("u", "oo"), ("ee", "i"), ("i", "ee"), ("aa", "a"), ("a", "aa"), ("ai", "e"), ("e", "ai"),
              ("ei", "ee"), ("w", "v"), ("v", "w"), ("ph", "f"), ("f", "ph"), ("z", "j"), ("j", "z"), ("dh", "d"),
              ("d", "dh"), ("th", "t"), ("t", "th"), ("bh", "b"), ("kh", "k"), ("gh", "g"), ("ch", "chh"))


def roman_variants(tok: str, depth: int = 2) -> list[str]:
    """Spellings reachable from `tok` with up to `depth` romanisation substitutions (and a doubled letter
    written once), nearest first."""
    seen, frontier, out = {tok}, [tok], []
    for _ in range(depth):
        nxt = []
        for w in frontier:
            cands = [w[:i] + w[i + 1:] for i in range(len(w) - 1) if w[i] == w[i + 1] and w[i] not in "aeiou"]
            for a, b in ROMAN_SUBS:
                start = w.find(a)
                while start != -1:
                    cands.append(w[:start] + b + w[start + len(a):])
                    start = w.find(a, start + 1)
            for c in cands:
                if c not in seen and len(c) >= 2:
                    seen.add(c)
                    nxt.append(c)
        out.extend(nxt)
        frontier = nxt
    return out


class QueryUnderstanding:
    def __init__(self, products: pd.DataFrame, categories: list[str], spell: bool = True, romanize: bool = True):
        self.categories = categories
        self.spell = spell
        self.romanize = romanize          # romanisation variants and split-compound joining (see roman_variants)
        # ---- synonym lexicon: alias phrase -> canonical type display text
        self.alias: dict[tuple[str, ...], tuple[str, str]] = {}
        for entries in CATALOG_SPEC.values():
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

    def _romanized(self, tok: str) -> str | None:
        """The known word an unknown token is a romanisation variant of, preferring lexicon words, then the
        fewest substitutions, then the more frequent word. None if no variant is known."""
        if len(tok) < 3 or any(ch.isdigit() for ch in tok):
            return None
        cache = self.__dict__.setdefault("_roman_cache", {})
        if tok not in cache:
            alias_words = self.__dict__.setdefault(
                "_alias_words", {w for k in list(self.alias) + list(self.cat_phrase) for w in k})
            best = None
            for rank, v in enumerate(roman_variants(tok)):
                if v in self.speller.freq:
                    key = (v not in alias_words, rank, -self.speller.freq[v])
                    if best is None or key < best[0]:
                        best = (key, v)
            cache[tok] = best[1] if best else None
        return cache[tok]

    def parse(self, raw: str) -> ParsedQuery:
        norm = normalize(raw)
        size, rest = extract_size(norm)
        toks = rest.split()
        corrections = {}
        known = self.speller.freq
        if self.romanize:                  # "tooth paste" -> "toothpaste": join a split word the catalogue has whole
            joined, i = [], 0
            while i < len(toks):
                pair = toks[i] + toks[i + 1] if i + 1 < len(toks) else ""
                if pair in known and not (toks[i] in known and toks[i + 1] in known):
                    corrections[f"{toks[i]} {toks[i + 1]}"] = toks[i] + toks[i + 1]
                    joined.append(toks[i] + toks[i + 1])
                    i += 2
                else:
                    joined.append(toks[i])
                    i += 1
            toks = joined
        fixed = []
        for t in toks:
            c = self._romanized(t) if self.romanize and t not in known else None
            if c is None:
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
