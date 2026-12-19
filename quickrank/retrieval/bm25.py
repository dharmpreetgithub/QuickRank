"""BM25F over a fielded product catalog, implemented on scipy sparse matrices.

Key trick: with BM25F the per-(doc, term) contribution does not depend on the
query, so the whole saturated, idf-weighted matrix is pre-computed at index
time. Scoring a query is then a sparse column gather + row sum, which is a few
hundred microseconds for a dark-store-sized catalog.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from quickrank.text.normalize import tokenize

DEFAULT_FIELDS = {  # field -> (weight, b)
    "type_display": (2.5, 0.3),
    "brand": (2.0, 0.0),
    "variant": (1.2, 0.3),
    "title": (1.0, 0.75),
    "category_display": (0.6, 0.3),
}
_UNITS = {"ml", "l", "g", "kg", "pc"}


def _index_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in _UNITS and not t.replace(".", "").isdigit()]


class BM25F:
    def __init__(self, products: pd.DataFrame, fields: dict | None = None, k1: float = 1.2):
        self.fields = fields or DEFAULT_FIELDS
        self.k1 = k1
        docs_by_field = {f: [_index_tokens(str(x)) for x in products[f].values] for f in self.fields}
        vocab: dict[str, int] = {}
        for toks_list in docs_by_field.values():
            for toks in toks_list:
                for t in toks:
                    vocab.setdefault(t, len(vocab))
        self.vocab = vocab
        n_docs, n_terms = len(products), len(vocab)
        pseudo_tf = sp.csr_matrix((n_docs, n_terms), dtype=np.float64)
        df_any = np.zeros(n_terms)
        for f, (w, b) in self.fields.items():
            rows, cols, vals = [], [], []
            lens = np.array([len(t) for t in docs_by_field[f]], dtype=np.float64)
            avg = max(lens.mean(), 1e-9)
            for d, toks in enumerate(docs_by_field[f]):
                if not toks:
                    continue
                norm = 1.0 - b + b * lens[d] / avg
                counts: dict[int, int] = {}
                for t in toks:
                    counts[vocab[t]] = counts.get(vocab[t], 0) + 1
                for tid, c in counts.items():
                    rows.append(d)
                    cols.append(tid)
                    vals.append(w * c / norm)
            m = sp.csr_matrix((vals, (rows, cols)), shape=(n_docs, n_terms))
            pseudo_tf = pseudo_tf + m
        df_any = np.asarray((pseudo_tf > 0).sum(axis=0)).ravel()
        idf = np.log(1.0 + (n_docs - df_any + 0.5) / (df_any + 0.5))
        sat = pseudo_tf.copy()
        sat.data = sat.data * (k1 + 1.0) / (sat.data + k1)
        self.idf = idf
        self.matrix = (sat @ sp.diags(idf)).tocsc()   # docs x terms, column access per query term
        self.n_docs = n_docs

    def term_ids(self, tokens: list[str]) -> list[int]:
        return [self.vocab[t] for t in tokens if t in self.vocab]

    def score(self, tokens: list[str]) -> np.ndarray:
        ids = self.term_ids(tokens)
        if not ids:
            return np.zeros(self.n_docs)
        return np.asarray(self.matrix[:, ids].sum(axis=1)).ravel()

    def search(self, tokens: list[str], k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        s = self.score(tokens)
        nz = np.flatnonzero(s)
        if len(nz) == 0:
            return nz, s[nz]
        if len(nz) > k:
            top = nz[np.argpartition(-s[nz], k - 1)[:k]]
        else:
            top = nz
        order = top[np.argsort(-s[top], kind="stable")]
        return order, s[order]
