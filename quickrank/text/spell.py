"""Symmetric-delete spell correction (the SymSpell idea), implemented from scratch.

Pre-computes every string reachable from each vocabulary word by deleting up
to `max_edit` characters. At query time the same deletes are generated for the
input token and intersected with that index, so candidate lookup is a handful
of hash probes instead of a scan over the vocabulary. Candidates are verified
with true Damerau-Levenshtein distance and ranked by (distance, -frequency).
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache


def _deletes(word: str, max_edit: int) -> set[str]:
    out = {word}
    frontier = {word}
    for _ in range(max_edit):
        nxt = set()
        for w in frontier:
            for i in range(len(w)):
                nxt.add(w[:i] + w[i + 1:])
        out |= nxt
        frontier = nxt
    return out


def damerau_levenshtein(a: str, b: str, limit: int = 3) -> int:
    """Optimal-string-alignment distance with early exit above `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2 = None
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        row_min = cur[0]
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
            row_min = min(row_min, cur[j])
        if row_min > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


class SpellCorrector:
    def __init__(self, vocab_freq: dict[str, int], max_edit: int = 2, min_len: int = 3):
        self.freq = dict(vocab_freq)
        self.max_edit = max_edit
        self.min_len = min_len
        self.index: dict[str, list[str]] = defaultdict(list)
        for w in self.freq:
            for d in _deletes(w, max_edit):
                self.index[d].append(w)
        self.correct = lru_cache(maxsize=50_000)(self._correct)

    def _allowed_edit(self, tok: str) -> int:
        # short tokens tolerate one edit only; otherwise "tea" -> "pea" style damage
        return 1 if len(tok) <= 4 else self.max_edit

    def _correct(self, tok: str) -> str:
        if tok in self.freq or len(tok) < self.min_len or any(ch.isdigit() for ch in tok):
            return tok
        limit = self._allowed_edit(tok)
        best: tuple[int, int, str] | None = None
        seen = set()
        for d in _deletes(tok, limit):
            for cand in self.index.get(d, ()):
                if cand in seen:
                    continue
                seen.add(cand)
                dist = damerau_levenshtein(tok, cand, limit)
                if dist <= limit:
                    key = (dist, -self.freq[cand], cand)
                    if best is None or key < best:
                        best = key
        return best[2] if best else tok
