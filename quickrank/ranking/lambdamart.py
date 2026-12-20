"""LambdaMART implemented from scratch, with optional inverse-propensity pair weights.

Training
  * Lambdas/Hessians for all queries are computed at once on a padded
    [n_queries, L, L] tensor (L = max list length), so one boosting round is a
    handful of numpy ops instead of a Python loop over queries.
  * Each round fits a CART regression tree (sklearn, used only as a split
    finder) with the second-order objective (target lambda/hessian, sample
    weight hessian), then overwrites the leaf values with the Newton step
    sum(lambda) / sum(hessian)  as in Burges (2010).
  * Unbiased LambdaMART: when `weights` are given (1/propensity of the clicked
    document's position), each pair (i preferred over j) is weighted by w_i.

Serving
  Trees are compiled into flat arrays and evaluated for all trees x all
  documents simultaneously, one tree level per numpy step. No per-tree Python
  call on the request path.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from sklearn.tree import DecisionTreeRegressor


def _pad(values: np.ndarray, offsets: np.ndarray, L: int, fill=0.0) -> np.ndarray:
    nq = len(offsets) - 1
    out = np.full((nq, L), fill, dtype=np.float64)
    lens = np.diff(offsets)
    rows = np.repeat(np.arange(nq), lens)
    cols = np.arange(len(values)) - np.repeat(offsets[:-1], lens)
    out[rows, cols] = values
    return out


def _unpad(m: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    lens = np.diff(offsets)
    rows = np.repeat(np.arange(len(lens)), lens)
    cols = np.arange(offsets[-1]) - np.repeat(offsets[:-1], lens)
    return m[rows, cols]


def ndcg_padded(scores: np.ndarray, labels: np.ndarray, mask: np.ndarray, k: int = 10,
                weights: np.ndarray | None = None) -> np.ndarray:
    """Per-query NDCG@k on padded arrays (ideal computed within the list).

    With `weights` (inverse propensities of clicked items) this is the IPS
    estimate of NDCG: each observed gain is up-weighted by 1/p(position it was
    logged at), which removes position bias from the validation metric itself.
    """
    gain = (2.0 ** np.where(mask, labels, 0) - 1.0) * (1.0 if weights is None else weights)
    s = np.where(mask, scores, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")
    g = np.take_along_axis(gain, order, axis=1)[:, :k]
    disc = 1.0 / np.log2(np.arange(2, g.shape[1] + 2))
    dcg = (g * disc).sum(1)
    ideal = -np.sort(-gain, axis=1)[:, :k]
    idcg = (ideal * disc[: ideal.shape[1]]).sum(1)
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), np.nan)


def ips_pairwise_loss(scores, labels, mask, weights, sigma: float = 1.0) -> float:
    """Mean IPS-weighted RankNet loss over preference pairs (lower is better).

    Smoother than click-NDCG@10 on sparse click logs, and unbiased with respect
    to position when `weights` are inverse propensities. Used for early stopping.
    """
    dS = scores[:, :, None] - scores[:, None, :]
    pair = (labels[:, :, None] > labels[:, None, :]) & mask[:, :, None] & mask[:, None, :]
    w = weights[:, :, None] * pair
    loss = np.logaddexp(0.0, -sigma * dS) * w
    return float(loss.sum() / max(w.sum(), 1e-12))


@dataclass
class CompiledForest:
    feature: np.ndarray     # [T, N] int
    threshold: np.ndarray   # [T, N] float32
    left: np.ndarray        # [T, N] int, -1 for leaf
    right: np.ndarray
    value: np.ndarray       # [T, N] leaf values (already multiplied by learning rate)
    depth: int
    base: float = 0.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        n = X.shape[0]
        T = self.feature.shape[0]
        node = np.zeros((T, n), dtype=np.int64)
        t_idx = np.arange(T)[:, None]
        d_idx = np.arange(n)[None, :]
        for _ in range(self.depth):
            f = self.feature[t_idx, node]
            leaf = self.left[t_idx, node] < 0
            go_left = X[d_idx, np.maximum(f, 0)] <= self.threshold[t_idx, node]
            nxt = np.where(go_left, self.left[t_idx, node], self.right[t_idx, node])
            node = np.where(leaf, node, nxt)
        return self.base + self.value[t_idx, node].sum(axis=0)

    def to_json(self) -> str:
        return json.dumps({k: (getattr(self, k).tolist() if isinstance(getattr(self, k), np.ndarray) else getattr(self, k))
                           for k in ("feature", "threshold", "left", "right", "value", "depth", "base")})

    @staticmethod
    def from_json(s: str) -> CompiledForest:
        d = json.loads(s)
        return CompiledForest(np.array(d["feature"], dtype=np.int64), np.array(d["threshold"], dtype=np.float32),
                              np.array(d["left"], dtype=np.int64), np.array(d["right"], dtype=np.int64),
                              np.array(d["value"], dtype=np.float64), int(d["depth"]), float(d["base"]))


class LambdaMART:
    def __init__(self, n_trees: int = 300, learning_rate: float = 0.08, max_depth: int = 6, min_samples_leaf: int = 50,
                 sigma: float = 1.0, ndcg_k: int = 10, subsample: float = 0.8, early_stopping: int = 40, seed: int = 0,
                 label_gain=None):
        self.n_trees = n_trees
        self.lr = learning_rate
        self.max_depth = max_depth
        self.min_leaf = min_samples_leaf
        self.sigma = sigma
        self.k = ndcg_k
        self.subsample = subsample
        self.early_stopping = early_stopping
        self.seed = seed
        # gain per integer label; default is the classic 2^y - 1
        self.label_gain = None if label_gain is None else np.asarray(label_gain, dtype=np.float64)
        self.trees: list[tuple] = []
        self.history: list[dict] = []
        self.feature_gain: np.ndarray | None = None

    # ------------------------------------------------------------ gradients
    def _gain(self, Y):
        return 2.0 ** Y - 1.0 if self.label_gain is None else self.label_gain[Y.astype(np.int64)]

    def _lambdas(self, S, Y, M, Wt, chunk: int | None = None):
        """Return (lambda, hessian) padded arrays. S,Y,M,Wt: [Q, L].

        Queries are bucketed by list length so each [chunk, l, l] pair tensor is sized to
        the bucket's longest list, not the global maximum (ESCI: median 16, max 188),
        and each bucket is capped around 2e7 pair elements to bound memory."""
        if chunk is None:
            lens = M.sum(1)
            order = np.argsort(lens, kind="stable")
            lam = np.zeros_like(S)
            hes = np.zeros_like(S)
            i = 0
            while i < len(order):
                l_max = max(int(lens[order[min(i + 1, len(order)) - 1]]), 1)
                n = max(1, int(2e7 // (l_max * l_max)))
                # grow the bucket while the longest list in it still fits the budget
                j = min(i + n, len(order))
                l_max = max(int(lens[order[j - 1]]), 1)
                j = min(i + max(1, int(2e7 // (l_max * l_max))), j)
                ix = order[i:j]
                l_cut = max(int(lens[ix].max()), 1)
                a, h = self._lambdas(S[ix, :l_cut], Y[ix, :l_cut], M[ix, :l_cut], Wt[ix, :l_cut], chunk=len(ix))
                lam[ix, :l_cut] = a
                hes[ix, :l_cut] = h
                i = j
            return lam, hes
        sigma = self.sigma
        s_masked = np.where(M, S, -np.inf)
        order = np.argsort(-s_masked, axis=1, kind="stable")
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(S.shape[1])[None, :].repeat(S.shape[0], 0), axis=1)
        disc = 1.0 / np.log2(rank + 2.0)
        # truncated NDCG@k: positions beyond k get zero discount
        disc = np.where(rank < self.k, disc, 0.0)
        gain = np.where(M, self._gain(Y), 0.0)
        ideal = -np.sort(-gain, axis=1)[:, : self.k]
        idcg = (ideal / np.log2(np.arange(2, ideal.shape[1] + 2))).sum(1)
        inv_idcg = np.where(idcg > 0, 1.0 / np.maximum(idcg, 1e-12), 0.0)[:, None, None]

        dS = S[:, :, None] - S[:, None, :]
        pair = (Y[:, :, None] > Y[:, None, :]) & M[:, :, None] & M[:, None, :]
        dndcg = np.abs((gain[:, :, None] - gain[:, None, :]) * (disc[:, :, None] - disc[:, None, :])) * inv_idcg
        rho = 1.0 / (1.0 + np.exp(np.clip(sigma * dS, -50, 50)))
        w = Wt[:, :, None]                                    # weight of the preferred doc i
        lam = np.where(pair, sigma * rho * dndcg * w, 0.0)
        hes = np.where(pair, sigma * sigma * rho * (1 - rho) * dndcg * w, 0.0)
        lam_i = lam.sum(2) - lam.sum(1)      # i gains when preferred, loses when j
        hes_i = hes.sum(2) + hes.sum(1)
        return lam_i, hes_i

    # ---------------------------------------------------------------- fit
    def fit(self, X: np.ndarray, y: np.ndarray, qid_offsets: np.ndarray, weights: np.ndarray | None = None,
            X_val=None, y_val=None, val_offsets=None, val_weights=None, log=print) -> LambdaMART:
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float32)
        L = int(np.diff(qid_offsets).max())
        Y = _pad(y, qid_offsets, L)
        M = _pad(np.ones(len(y)), qid_offsets, L).astype(bool)
        Wt = _pad(np.ones(len(y)) if weights is None else weights, qid_offsets, L)
        F = np.zeros(len(y))
        if X_val is not None:
            Lv = int(np.diff(val_offsets).max())
            Yv = _pad(y_val, val_offsets, Lv)
            Mv = _pad(np.ones(len(y_val)), val_offsets, Lv).astype(bool)
            Fv = np.zeros(len(y_val))
            Wv = None if val_weights is None else _pad(val_weights, val_offsets, Lv)
            X_val = np.asarray(X_val, dtype=np.float32)
        best, best_iter = np.inf, 0
        self.feature_gain = np.zeros(X.shape[1])
        for it in range(self.n_trees):
            lam, hes = self._lambdas(_pad(F, qid_offsets, L), Y, M, Wt)
            g = _unpad(lam, qid_offsets)
            h = _unpad(hes, qid_offsets)
            rows = np.flatnonzero(rng.random(len(g)) < self.subsample)
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_leaf=self.min_leaf,
                                         random_state=int(rng.integers(1 << 30)))
            # Newton boosting (as in XGBoost/LightGBM): fit the tree to g/h with sample weight h, i.e.
            # minimise sum_i h_i (g_i/h_i - f(x_i))^2. Heavily IPW-weighted rows scale g and h together,
            # so they get more say in the split without becoming squared-error outliers.
            hr = h[rows]
            tree.fit(X[rows], g[rows] / (hr + 1e-9), sample_weight=hr + 1e-12)
            leaves = tree.apply(X)
            sum_g = np.bincount(leaves, weights=g, minlength=tree.tree_.node_count)
            sum_h = np.bincount(leaves, weights=h, minlength=tree.tree_.node_count)
            leaf_val = np.where(sum_h > 1e-12, sum_g / (sum_h + 1e-6), 0.0) * self.lr
            F += leaf_val[leaves]
            self.trees.append((tree, leaf_val))
            self.feature_gain += tree.tree_.compute_feature_importances(normalize=False)
            rec = {"iter": it + 1}
            if X_val is not None:
                Fv += leaf_val[tree.apply(X_val)]
                Sv = _pad(Fv, val_offsets, Lv)
                rec["val_ndcg"] = float(np.nanmean(ndcg_padded(Sv, Yv, Mv, self.k, Wv)))
                v = ips_pairwise_loss(Sv, Yv, Mv, np.ones_like(Yv) if Wv is None else Wv, self.sigma)
                rec["val_pair_loss"] = v
                if v < best - 1e-6:
                    best, best_iter = v, it + 1
                elif it + 1 - best_iter >= self.early_stopping:
                    log(f"  early stop at {it + 1}; best val pairwise loss {best:.4f} @ {best_iter}")
                    break
            self.history.append(rec)
            if (it + 1) % 50 == 0:
                log(f"  iter {it + 1}: " + ", ".join(f"{k}={v:.4f}" for k, v in rec.items() if k != "iter"))
        if X_val is not None and best_iter:
            self.trees = self.trees[:best_iter]
        self.forest = self.compile()
        return self

    def compile(self) -> CompiledForest:
        T = len(self.trees)
        N = max(t.tree_.node_count for t, _ in self.trees)
        feat = np.zeros((T, N), dtype=np.int64)
        thr = np.zeros((T, N), dtype=np.float32)
        left = -np.ones((T, N), dtype=np.int64)
        right = -np.ones((T, N), dtype=np.int64)
        val = np.zeros((T, N))
        depth = 0
        for i, (t, lv) in enumerate(self.trees):
            tr = t.tree_
            n = tr.node_count
            feat[i, :n] = np.maximum(tr.feature, 0)
            thr[i, :n] = tr.threshold.astype(np.float32)
            left[i, :n] = tr.children_left
            right[i, :n] = tr.children_right
            val[i, :n] = np.where(tr.children_left < 0, lv[:n], 0.0)
            depth = max(depth, tr.max_depth)
        return CompiledForest(feat, thr, left, right, val, depth)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forest.predict(X)
