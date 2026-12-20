"""The search engine: query understanding -> hybrid retrieval -> features -> LambdaMART -> business rules.

One object serves offline evaluation and the online API. Every stage reports
its latency, and the ranking stage can be skipped (graceful degradation) when
the request's latency budget is already spent.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from quickrank.personalization.profiles import BehaviourStats
from quickrank.ranking.features import ProductTable, build_features
from quickrank.ranking.lambdamart import CompiledForest
from quickrank.ranking.query_classifier import QueryTypeClassifier
from quickrank.retrieval.hybrid import HybridRetriever
from quickrank.text.query_understanding import QueryUnderstanding


@dataclass
class SearchResult:
    ids: np.ndarray
    scores: np.ndarray
    parsed: object
    n_candidates: int
    timings_ms: dict = field(default_factory=dict)
    degraded: str | None = None
    unavailable_exact: list = field(default_factory=list)


class SearchEngine:
    def __init__(self, qu: QueryUnderstanding, retriever: HybridRetriever, pt: ProductTable, stats: BehaviourStats,
                 qclf: QueryTypeClassifier | None, model: CompiledForest | None, rerank_depth: int = 60):
        self.qu, self.retriever, self.pt, self.stats, self.qclf, self.model = qu, retriever, pt, stats, qclf, model
        # The ranker only ever saw first-stage top results during training (that is what was shown to
        # users), so it re-orders the head of the RRF list rather than all 200 candidates.
        self.rerank_depth = rerank_depth
        self.zero_features: list[int] = []      # for ablations: feature columns forced to 0

    def search(self, query: str, user: int | None, in_stock: np.ndarray, k: int = 20, mode: str = "ltr",
               oos_policy: str = "demote", budget_ms: float | None = None, candidates=None,
               parsed=None) -> SearchResult:
        """mode: ltr | hybrid | bm25 | dense. oos_policy: demote | filter | none."""
        t0 = time.perf_counter()
        timings = {}
        pq = parsed if parsed is not None else self.qu.parse(query)
        timings["query_understanding"] = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        if candidates is None:
            cand = self.retriever.retrieve(pq, use_lex=mode != "dense", use_dense=mode != "bm25")
        else:
            cand = candidates
        timings["retrieval"] = (time.perf_counter() - t1) * 1e3
        degraded = None
        if mode == "bm25":
            order = np.argsort(-cand.bm25, kind="stable")
            scores = cand.bm25[order]
        elif mode == "dense":
            order = np.argsort(-cand.dense, kind="stable")
            scores = cand.dense[order]
        elif mode == "hybrid" or self.model is None:
            order = np.arange(len(cand.ids))
            scores = cand.rrf
        else:
            elapsed = (time.perf_counter() - t0) * 1e3
            if budget_ms is not None and elapsed > budget_ms * 0.6:
                degraded = "ranking_skipped_budget"
                order = np.arange(len(cand.ids))
                scores = cand.rrf
            else:
                t2 = time.perf_counter()
                # rank in-stock candidates first so the re-rank window is spent on buyable items
                pre = np.argsort(~in_stock[cand.ids], kind="stable") if oos_policy != "none" else np.arange(len(cand.ids))
                head, tail = pre[: self.rerank_depth], pre[self.rerank_depth:]
                hc = cand.take(head)
                X = build_features(pq, hc, self.pt, self.stats, in_stock, user, self.qclf)
                if self.zero_features:
                    X[:, self.zero_features] = 0.0
                timings["features"] = (time.perf_counter() - t2) * 1e3
                t3 = time.perf_counter()
                try:
                    s = self.model.predict(X)
                except Exception:          # never fail a search because of the model
                    degraded = "ranking_error"
                    s = hc.rrf
                timings["model"] = (time.perf_counter() - t3) * 1e3
                o = np.argsort(-s, kind="stable")
                order = np.concatenate([head[o], tail])
                scores = np.concatenate([s[o], np.full(len(tail), s.min() - 1.0 if len(s) else 0.0)])
        ids = cand.ids[order]
        # ---- business rules: a quick-commerce user cannot buy what the store does not have
        avail = in_stock[ids] if len(ids) else np.array([], bool)
        unavailable_exact = []
        if oos_policy == "filter":
            ids, scores = ids[avail], scores[avail]
        elif oos_policy == "demote":
            unavailable_exact = ids[~avail][:3].tolist()
            ids = np.concatenate([ids[avail], ids[~avail]])
            scores = np.concatenate([scores[avail], scores[~avail]])
        timings["total"] = (time.perf_counter() - t0) * 1e3
        return SearchResult(ids[:k], scores[:k], pq, len(cand.ids), timings, degraded, unavailable_exact)

    def substitutes(self, product_id: int, in_stock: np.ndarray, k: int = 3) -> np.ndarray:
        """In-stock items of the same product type, closest in embedding space and pack size."""
        pt = self.pt
        same = np.flatnonzero((pt.type_id == pt.type_id[product_id]) & in_stock)
        same = same[same != product_id]
        if len(same) == 0:
            return same
        v = self.retriever.prod_vecs
        sim = v[same] @ v[product_id]
        size_pen = np.abs(np.log(pt.size_base[same] / pt.size_base[product_id]))
        price_pen = np.abs(pt.log_price[same] - pt.log_price[product_id])
        score = sim - 0.3 * size_pen - 0.2 * price_pen
        return same[np.argsort(-score)[:k]]
