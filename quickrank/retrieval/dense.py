"""Dense retrieval: a two-tower encoder over character n-grams, plus an IVF index.

Encoder
  x  = TF-IDF over char n-grams (2..4, word-bounded)  -> robust to typos / Hinglish spellings
  e  = normalize(x @ W)                                 -> shared tower for queries and products
  W is initialised with truncated SVD (LSA) and then fine-tuned on logged
  (query, clicked product) pairs with an in-batch-negatives softmax loss.
  Gradients are derived by hand (no autograd framework is available here).

IVF index
  k-means coarse quantiser; a query probes the `nprobe` closest lists and does
  exact inner products inside them. Recall/latency vs. exact search is measured
  in scripts/benchmark_ann.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from quickrank.text.normalize import normalize


def product_text(df: pd.DataFrame) -> list[str]:
    return [normalize(f"{t} {v} {b} {c}") for t, v, b, c in
            zip(df.type_display, df.variant, df.brand, df.category_display)]


def _l2(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-9)


def contrastive_loss_grad(W: np.ndarray, Xq: sp.csr_matrix, prod_X: sp.csr_matrix, pid: np.ndarray,
                          tau: float) -> tuple[float, np.ndarray]:
    """In-batch softmax loss and its exact gradient w.r.t. W.

    L = mean_i -log softmax_j(<q_i, p_j>/tau)_i, q = norm(Xq W), p = norm(Xp W).
    Other rows that are the same product as row i are masked out as negatives.
    """
    Xp = prod_X[pid]
    Uq = np.asarray(Xq @ W)
    Up = np.asarray(Xp @ W)
    nq = np.linalg.norm(Uq, axis=1, keepdims=True) + 1e-9
    npn = np.linalg.norm(Up, axis=1, keepdims=True) + 1e-9
    Q, P = Uq / nq, Up / npn
    B = len(pid)
    S = Q @ P.T / tau
    same = (pid[:, None] == pid[None, :]) & ~np.eye(B, dtype=bool)
    S = np.where(same, -1e9, S)
    S = S - S.max(axis=1, keepdims=True)
    Pr = np.exp(S)
    Pr /= Pr.sum(axis=1, keepdims=True)
    loss = float(-np.log(np.diag(Pr) + 1e-12).mean())
    G = (Pr - np.eye(B)) / B / tau                  # dL/d(Q P^T)
    dQ = G @ P
    dP = G.T @ Q
    # back through L2 normalisation: d(u/|u|)/du = (I - n n^T)/|u|
    dUq = (dQ - (dQ * Q).sum(1, keepdims=True) * Q) / nq
    dUp = (dP - (dP * P).sum(1, keepdims=True) * P) / npn
    gW = np.asarray(Xq.T @ dUq) + np.asarray(Xp.T @ dUp)
    return loss, gW


class DenseEncoder:
    def __init__(self, dim: int = 96, seed: int = 0):
        self.dim = dim
        self.seed = seed
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=1)
        self.W: np.ndarray | None = None

    # --------------------------------------------------------------- fitting
    def fit_lsa(self, texts: list[str]) -> "DenseEncoder":
        X = self.vec.fit_transform(texts)
        svd = TruncatedSVD(self.dim, random_state=self.seed)
        svd.fit(X)
        self.W = svd.components_.T.astype(np.float64)        # [n_features, dim]
        return self

    def featurize(self, texts: list[str]) -> sp.csr_matrix:
        return self.vec.transform([normalize(t) for t in texts])

    def encode(self, texts: list[str]) -> np.ndarray:
        return _l2(np.asarray(self.featurize(texts) @ self.W))

    def encode_sparse(self, X: sp.csr_matrix) -> np.ndarray:
        return _l2(np.asarray(X @ self.W))

    def fine_tune(self, query_texts: list[str], prod_X: sp.csr_matrix, prod_idx: np.ndarray, epochs: int = 3,
                  batch: int = 256, lr: float = 2e-3, tau: float = 0.05, l2: float = 1e-6,
                  log=print) -> list[float]:
        """In-batch-negatives contrastive fine-tuning of W.

        L = mean_i  -log softmax_j( <q_i, p_j> / tau )_i   with q, p L2-normalised.
        Duplicate products inside a batch are masked so they are not used as negatives.
        """
        rng = np.random.default_rng(self.seed)
        Xq_all = self.featurize(query_texts)
        W = self.W.copy()
        m = np.zeros_like(W)
        v = np.zeros_like(W)
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        hist = []
        n = len(query_texts)
        for ep in range(epochs):
            perm = rng.permutation(n)
            losses = []
            for s in range(0, n - batch + 1, batch):
                idx = perm[s:s + batch]
                loss, gW = contrastive_loss_grad(W, Xq_all[idx], prod_X, prod_idx[idx], tau)
                losses.append(loss)
                gW = gW + l2 * W
                step += 1
                m = b1 * m + (1 - b1) * gW
                v = b2 * v + (1 - b2) * gW * gW
                W -= lr * (m / (1 - b1 ** step)) / (np.sqrt(v / (1 - b2 ** step)) + eps)
            hist.append(float(np.mean(losses)))
            log(f"  two-tower epoch {ep + 1}: in-batch softmax loss {hist[-1]:.4f}")
        self.W = W
        return hist


class IVFIndex:
    """Inverted-file ANN index over L2-normalised vectors (inner-product search)."""

    def __init__(self, nlist: int = 48, seed: int = 0):
        self.nlist = nlist
        self.seed = seed

    def build(self, X: np.ndarray) -> "IVFIndex":
        self.X = X.astype(np.float32)
        km = KMeans(self.nlist, n_init=2, random_state=self.seed).fit(self.X)
        self.centroids = _l2(km.cluster_centers_).astype(np.float32)
        assign = km.labels_
        order = np.argsort(assign, kind="stable")
        self.ids = order
        self.offsets = np.searchsorted(assign[order], np.arange(self.nlist + 1))
        self.Xs = self.X[order]
        return self

    def search(self, q: np.ndarray, k: int = 100, nprobe: int = 8) -> tuple[np.ndarray, np.ndarray]:
        q = q.astype(np.float32).ravel()
        lists = np.argpartition(-(self.centroids @ q), min(nprobe, self.nlist) - 1)[:nprobe]
        segs = [np.arange(self.offsets[c], self.offsets[c + 1]) for c in lists]
        rows = np.concatenate(segs) if segs else np.array([], dtype=np.int64)
        if len(rows) == 0:
            return rows, np.array([])
        s = self.Xs[rows] @ q
        kk = min(k, len(rows))
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.argsort(-s[top])]
        return self.ids[rows[top]], s[top]

    def exact(self, q: np.ndarray, k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        s = self.X @ q.astype(np.float32).ravel()
        kk = min(k, len(s))
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.argsort(-s[top])]
        return top, s[top]
