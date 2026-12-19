"""Vectorised BM25 for large corpora (1M+ documents), built on scikit-learn's CountVectorizer.

The v1 BM25F (`bm25.py`) tokenises in Python and suits a 3k-SKU dark-store catalog.
At ESCI scale (1.2M products) that is too slow, so this index:
  * tokenises in C via CountVectorizer,
  * precomputes the query-independent BM25 weight of every (doc, term) once,
  * scores a query against the corpus with a sparse column gather (`search`), or
    scores many explicit (query, doc) pairs at once (`score_pairs`) for LTR features.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

TOKEN = r"(?u)\b\w+\b"


class BM25Index:
    def __init__(self, k1: float = 1.2, b: float = 0.75, min_df: int = 1, dtype=np.float32):
        self.k1, self.b, self.min_df, self.dtype = k1, b, min_df, dtype
        self.cv = CountVectorizer(token_pattern=TOKEN, lowercase=True, min_df=min_df, dtype=np.int32)

    def fit(self, docs: list[str]) -> BM25Index:
        tf = self.cv.fit_transform(docs).tocsr().astype(self.dtype)
        n = tf.shape[0]
        dl = np.asarray(tf.sum(1)).ravel()
        avg = max(dl.mean(), 1e-9)
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(self.dtype)
        rows = np.repeat(np.arange(n), np.diff(tf.indptr))
        denom = tf.data + self.k1 * (1 - self.b + self.b * dl[rows] / avg)
        tf.data = (tf.data * (self.k1 + 1) / denom * self.idf[tf.indices]).astype(self.dtype)
        self.W = tf                     # docs x terms, CSR (row gather for pairs)
        self._Wc = None                 # lazily built CSC for corpus search
        self.n_docs = n
        return self

    def query_matrix(self, queries: list[str]) -> sp.csr_matrix:
        Q = self.cv.transform(queries).tocsr()
        Q.data[:] = 1                   # query term presence (repeated query terms do not double count)
        return Q.astype(self.dtype)

    def score_pairs(self, queries: list[str], doc_rows: np.ndarray) -> np.ndarray:
        """BM25(q_i, d_i) for aligned arrays of queries and document row indices."""
        Q = self.query_matrix(queries)
        D = self.W[doc_rows]
        return np.asarray(Q.multiply(D).sum(1)).ravel()

    def coverage_pairs(self, queries: list[str], doc_rows: np.ndarray, q_lens: np.ndarray) -> np.ndarray:
        """Fraction of each query's tokens that occur in its paired document (sparse, no Python sets)."""
        Q = self.query_matrix(queries)
        D = self.W[doc_rows].copy()
        D.data[:] = 1
        hit = np.asarray(Q.multiply(D).sum(1)).ravel()
        return hit / np.maximum(q_lens, 1)

    def search(self, query: str, k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        if self._Wc is None:
            self._Wc = self.W.tocsc()
        terms = self.query_matrix([query]).indices
        if len(terms) == 0:
            return np.array([], dtype=np.int64), np.array([], dtype=self.dtype)
        s = np.asarray(self._Wc[:, terms].sum(1)).ravel()
        nz = np.flatnonzero(s)
        if len(nz) > k:
            nz = nz[np.argpartition(-s[nz], k - 1)[:k]]
        order = nz[np.argsort(-s[nz], kind="stable")]
        return order, s[order]
