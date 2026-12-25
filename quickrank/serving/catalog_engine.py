"""Real-catalog engine: hybrid retrieval over 1.2M Amazon ESCI products + LightGBM re-ranking.

Serving path for one query:
  1. BM25 over title/brand/colour, top 200          (sparse column gather)
  2. two-tower query vector -> FAISS IVF, top 200    (nprobe tuned in esci/retrieval.py)
  3. reciprocal-rank fusion -> top 100 candidates
  4. pointwise features -> LightGBM LambdaMART -> top k

`serving_features` below is the only feature code: build_serving.py trains the
ranker with it and the engine serves with it, so the two cannot drift apart.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING

import faiss
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from quickrank.retrieval.sparse_bm25 import BM25Index

if TYPE_CHECKING:     # imported in load(): keeps serving_features/rrf importable without PyTorch
    from quickrank.models.two_tower import TwoTowerEncoder

WORD = re.compile(r"\w+")
NUM = re.compile(r"\d+(?:\.\d+)?")
SERVING_FEATURES = ["bm25_tbc", "q_cov_title", "phrase_in_title", "brand_in_query", "num_in_query", "num_match",
                    "two_tower_cos", "q_len", "title_len", "has_brand"]


def serving_features(queries: list[str], rows: np.ndarray, bm25: BM25Index, qvec: np.ndarray, pvec: np.ndarray,
                     titles: np.ndarray, brands: np.ndarray) -> np.ndarray:
    """queries[i] is scored against corpus row rows[i]. qvec[i] is the query embedding for pair i."""
    n = len(rows)
    X = np.zeros((n, len(SERVING_FEATURES)), dtype=np.float32)
    X[:, 0] = bm25.score_pairs(queries, rows)
    cache: dict[str, tuple] = {}
    for j, (q, r) in enumerate(zip(queries, rows)):
        if q not in cache:
            ql = q.lower()
            cache[q] = (ql, set(WORD.findall(ql)), set(NUM.findall(ql)))
        ql, qt, qn = cache[q]
        t = titles[r]
        tt = set(WORD.findall(t))
        X[j, 1] = len(qt & tt) / max(len(qt), 1)
        X[j, 2] = float(ql in t)
        b = brands[r]
        X[j, 3] = float(bool(b) and b in ql)
        X[j, 4] = float(bool(qn))
        X[j, 5] = len(qn & set(NUM.findall(t))) / len(qn) if qn else 0.0
        X[j, 7] = len(qt)
        X[j, 8] = len(tt)
        X[j, 9] = float(bool(b))
    X[:, 6] = np.einsum("ij,ij->i", qvec, np.asarray(pvec[rows], dtype=np.float32))
    return X


def rrf(lists: list[np.ndarray], k: int = 60) -> tuple[np.ndarray, dict]:
    score: dict[int, float] = {}
    src: dict[int, list] = {}
    for name, lst in lists:
        for r, d in enumerate(lst):
            d = int(d)
            score[d] = score.get(d, 0.0) + 1.0 / (k + r + 1)
            src.setdefault(d, []).append(name)
    ids = np.array(sorted(score, key=score.get, reverse=True), dtype=np.int64)
    return ids, src


class CatalogEngine:
    def __init__(self, corpus: pd.DataFrame, bm25: BM25Index, index, retrieval_encoder: TwoTowerEncoder,
                 rerank_encoder: TwoTowerEncoder, pvec: np.ndarray, ranker: lgb.Booster, nprobe: int = 32,
                 meta: dict | None = None):
        """retrieval_encoder: query tower for the FAISS index (trained for recall over the corpus).
        rerank_encoder + pvec: the re-ranking encoder whose cosine is a ranker feature (float16 vectors)."""
        self.corpus, self.bm25, self.index, self.ranker = corpus, bm25, index, ranker
        self.retrieval_encoder, self.encoder, self.pvec = retrieval_encoder, rerank_encoder, pvec
        self.index.nprobe = nprobe
        self.titles = corpus.product_title.str.lower().to_numpy(dtype=object)
        self.brands = corpus.product_brand.str.lower().to_numpy(dtype=object)
        # plain object arrays for result rows: pandas' Arrow-backed `iloc` cost ~26 ms per query here,
        # three times the whole retrieval + ranking pipeline (profiled)
        self._ids = corpus.product_id.to_numpy(dtype=object)
        self._title = corpus.product_title.to_numpy(dtype=object)
        self._brand = corpus.product_brand.to_numpy(dtype=object)
        self._color = corpus.product_color.to_numpy(dtype=object)
        self.meta = meta or {}

    @property
    def size(self) -> int:
        return len(self.corpus)

    @classmethod
    def load(cls, d: str | Path, threads: int = 2) -> CatalogEngine:
        from quickrank.models.two_tower import TwoTowerEncoder
        d = Path(d)
        faiss.omp_set_num_threads(threads)
        corpus = pd.read_parquet(d / "catalog.parquet")
        bm25 = joblib.load(d / "bm25.joblib")
        bm25._Wc = bm25.W.tocsc()          # column-major copy for corpus search, built once at load
        index = faiss.read_index(str(d / "faiss_ivf.index"))
        # read fully into RAM (311 MB): memory-mapping it made the first ~30 queries after a cold start pay
        # random disk reads in the re-rank stage (median 375 ms over the first 10, vs 6 ms once warm)
        pvec = np.load(d / "rerank_product_vectors_f16.npy")
        ret = TwoTowerEncoder.load(d / "retrieval_two_tower.pt", threads=threads)
        enc = TwoTowerEncoder.load(d / "two_tower.pt", threads=threads)
        ranker = lgb.Booster(model_file=str(d / "serving_ranker.txt"))
        meta = json.loads((d / "serving_report.json").read_text()) if (d / "serving_report.json").exists() else {}
        return cls(corpus, bm25, index, ret, enc, pvec, ranker, meta.get("nprobe", 32), meta)

    def search(self, q: str, k: int = 20, depth: int = 200, rerank: int = 100) -> dict:
        t = {}
        t0 = time.perf_counter()
        lex, _ = self.bm25.search(q, depth)
        t["bm25"] = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        _, I = self.index.search(self.retrieval_encoder.encode([q], "query").astype(np.float32), depth)
        dense = I[0][I[0] >= 0]
        t["dense"] = (time.perf_counter() - t1) * 1e3
        t2 = time.perf_counter()
        ids, src = rrf([("bm25", lex), ("dense", dense)])
        ids = ids[:rerank]
        t["fuse"] = (time.perf_counter() - t2) * 1e3
        t3 = time.perf_counter()
        if len(ids):
            qv = self.encoder.encode([q], "query").astype(np.float32)
            X = serving_features([q] * len(ids), ids, self.bm25, np.repeat(qv, len(ids), 0), self.pvec,
                                 self.titles, self.brands)
            s = self.ranker.predict(X)
            order = np.argsort(-s, kind="stable")[:k]
            ids, s = ids[order], s[order]
        else:
            s = np.array([])
        t["rerank"] = (time.perf_counter() - t3) * 1e3
        results = [{"product_id": self._ids[i], "title": self._title[i], "brand": self._brand[i],
                    "color": self._color[i], "score": float(sc), "retrieved_by": src[int(i)]} for sc, i in zip(s, ids)]
        t["total"] = (time.perf_counter() - t0) * 1e3
        return {"query": q, "n_candidates": int(len(src)), "model": "lightgbm_lambdamart",
                "timings_ms": {kk: round(v, 3) for kk, v in t.items()}, "results": results}
