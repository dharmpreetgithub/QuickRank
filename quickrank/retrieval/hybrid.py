"""Candidate generation: lexical + dense + category channel, fused with Reciprocal Rank Fusion.

RRF is used instead of score interpolation because BM25 and cosine scores live
on different, query-dependent scales; ranks do not. The per-channel scores and
ranks are kept for the learning-to-rank stage.

Rank features are defined against fixed-depth channel lists (rank inside the
top-`k` lexical / dense list, 0 if absent). That definition is identical
whether we score the service's own candidates or an arbitrary logged list
during training, which keeps training and serving features consistent.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from quickrank.retrieval.bm25 import BM25F
from quickrank.retrieval.dense import DenseEncoder, IVFIndex
from quickrank.text.query_understanding import ParsedQuery


@dataclass
class Candidates:
    ids: np.ndarray            # product ids, fused order (or the order supplied)
    rrf: np.ndarray
    bm25: np.ndarray           # BM25F score (0 if no term overlap)
    bm25_rank: np.ndarray      # 1-based rank in lexical top-k, 0 = absent
    dense: np.ndarray          # cosine similarity to the query embedding
    dense_rank: np.ndarray     # 1-based rank in dense top-k, 0 = absent
    qvec: np.ndarray

    def take(self, idx: np.ndarray) -> "Candidates":
        return Candidates(self.ids[idx], self.rrf[idx], self.bm25[idx], self.bm25_rank[idx], self.dense[idx],
                          self.dense_rank[idx], self.qvec)


class HybridRetriever:
    def __init__(self, bm25: BM25F, encoder: DenseEncoder, ivf: IVFIndex, prod_vecs: np.ndarray,
                 cat_ids: np.ndarray, popularity: np.ndarray, rrf_k: int = 60, k_lex: int = 150,
                 k_dense: int = 150, k_cat: int = 60, nprobe: int = 8):
        self.bm25 = bm25
        self.encoder = encoder
        self.ivf = ivf
        self.prod_vecs = prod_vecs.astype(np.float32)
        self.cat_ids = cat_ids
        self.popularity = popularity      # observable popularity (e.g. sales), used for the category channel
        self.rrf_k, self.k_lex, self.k_dense, self.k_cat, self.nprobe = rrf_k, k_lex, k_dense, k_cat, nprobe

    def encode_query(self, pq: ParsedQuery) -> np.ndarray:
        return self.encoder.encode([pq.rewritten or pq.normalized])[0].astype(np.float32)

    def channels(self, pq: ParsedQuery, use_lex=True, use_dense=True, exact_dense=False):
        bm_full = self.bm25.score(pq.tokens) if use_lex else np.zeros(self.bm25.n_docs)
        nz = np.flatnonzero(bm_full)
        if len(nz) > self.k_lex:
            nz = nz[np.argpartition(-bm_full[nz], self.k_lex - 1)[: self.k_lex]]
        lex_ids = nz[np.argsort(-bm_full[nz], kind="stable")]
        qv = self.encode_query(pq)
        if use_dense:
            d_ids, _ = (self.ivf.exact(qv, self.k_dense) if exact_dense else self.ivf.search(qv, self.k_dense, self.nprobe))
        else:
            d_ids = np.array([], dtype=np.int64)
        if pq.category_id is not None:
            in_cat = np.flatnonzero(self.cat_ids == pq.category_id)
            cat_ids = in_cat[np.argsort(-self.popularity[in_cat], kind="stable")[: self.k_cat]]
        else:
            cat_ids = np.array([], dtype=np.int64)
        return bm_full, lex_ids, d_ids, cat_ids, qv

    def retrieve(self, pq: ParsedQuery, k_out: int = 200, restrict_to: np.ndarray | None = None,
                 use_lex=True, use_dense=True, exact_dense=False, channels=None) -> Candidates:
        bm_full, lex_ids, d_ids, cat_ids, qv = channels or self.channels(pq, use_lex, use_dense, exact_dense)
        n = self.bm25.n_docs
        lex_rank = np.zeros(n, dtype=np.int64)
        lex_rank[lex_ids] = np.arange(1, len(lex_ids) + 1)
        d_rank = np.zeros(n, dtype=np.int64)
        d_rank[d_ids] = np.arange(1, len(d_ids) + 1)
        c_rank = np.zeros(n, dtype=np.int64)
        c_rank[cat_ids] = np.arange(1, len(cat_ids) + 1)
        if restrict_to is not None:
            ids = np.asarray(restrict_to, dtype=np.int64)
        else:
            ids = np.unique(np.concatenate([lex_ids, d_ids, cat_ids]))
        def rrf_of(r):
            return np.where(r > 0, 1.0 / (self.rrf_k + r), 0.0)
        rrf = rrf_of(lex_rank[ids]) + rrf_of(d_rank[ids]) + rrf_of(c_rank[ids])
        if restrict_to is None:
            order = np.argsort(-rrf, kind="stable")[:k_out]
            ids, rrf = ids[order], rrf[order]
        dense = self.prod_vecs[ids] @ qv
        return Candidates(ids, rrf, bm_full[ids], lex_rank[ids], dense.astype(np.float64), d_rank[ids], qv)
