"""Learned query -> product-type classifier, trained on click logs.

Recovers intents the lexicon does not know (unseen Hinglish spellings, odd
typos) from what users actually clicked. Character n-grams let it generalise
to spellings it never saw in training.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class QueryTypeClassifier:
    def __init__(self, n_types: int, C: float = 8.0):
        self.n_types = n_types
        self.C = C
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.word = TfidfVectorizer(analyzer="word", token_pattern=r"[a-z0-9]+")
        self.proba = lru_cache(maxsize=100_000)(self._proba)

    def __getstate__(self):
        d = dict(self.__dict__)
        d.pop("proba", None)
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        self.proba = lru_cache(maxsize=100_000)(self._proba)

    def _X(self, texts, fit=False):
        if fit:
            return sp.hstack([self.char.fit_transform(texts), self.word.fit_transform(texts)]).tocsr()
        return sp.hstack([self.char.transform(texts), self.word.transform(texts)]).tocsr()

    def fit(self, queries: list[str], clicked_types: list[int]) -> "QueryTypeClassifier":
        cnt = Counter(zip(queries, clicked_types))
        qs = [q for q, _ in cnt]
        ys = np.array([t for _, t in cnt])
        w = np.array(list(cnt.values()), dtype=float)
        X = self._X(qs, fit=True)
        self.model = LogisticRegression(C=self.C, max_iter=300)
        self.model.fit(X, ys, sample_weight=np.sqrt(w))   # sqrt damps head-query dominance
        self.classes_ = self.model.classes_
        return self

    def _proba(self, query: str) -> np.ndarray:
        out = np.zeros(self.n_types)
        p = self.model.predict_proba(self._X([query]))[0]
        out[self.classes_] = p
        out.setflags(write=False)
        return out
