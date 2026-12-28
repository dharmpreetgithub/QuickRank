""""Frequently bought together" from purchase baskets.

A basket is one shopper's purchases on one day of the simulated logs (the logs have search sessions, not orders,
so a shopper-day is the closest thing to a basket). Two signals, both counted on training baskets only:

* item level: how often two products are bought in the same basket, normalised by how often each is bought
  (cosine), so best-sellers don't top every list;
* type level: the same for product types (milk with bread), which is much denser than the item counts. A type's
  score is spread over its products by their popularity.

score(j | basket) = Σ_i item_cos(i, j) + λ · Σ_i type_cos(type i, type j) · share(j in its type) + ε · popularity(j)

λ and ε were chosen on a validation split of the training days (scripts/eval_copurchase.py), not on the test days.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import sparse


class CoPurchase:
    def __init__(self, n_items: int, item_type: np.ndarray, lam: float = 1.0, eps: float = 1e-3):
        self.n = n_items
        self.item_type = np.asarray(item_type, int)
        self.n_types = int(self.item_type.max()) + 1
        self.lam, self.eps = lam, eps

    def fit(self, baskets: list[list[int]]) -> CoPurchase:
        rows, cols = [], []
        for b, items in enumerate(baskets):
            for i in set(items):
                rows.append(b)
                cols.append(i)
        X = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(baskets), self.n))
        cnt = np.asarray(X.sum(0)).ravel()
        C = (X.T @ X).tocsr()
        C.setdiag(0)
        C.eliminate_zeros()
        d = 1.0 / np.sqrt(np.maximum(cnt, 1))
        self.item_cos = sparse.diags(d) @ C @ sparse.diags(d)
        self.item_cos = self.item_cos.tocsr()
        T = sparse.csr_matrix((np.ones(len(cols), np.float32), (np.arange(len(cols)), self.item_type[cols])),
                              shape=(len(cols), self.n_types))
        B = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, np.arange(len(rows)))),
                              shape=(len(baskets), len(rows)))
        XT = (B @ T)
        XT.data[:] = 1.0                                   # a type counts once per basket
        tcnt = np.asarray(XT.sum(0)).ravel()
        TC = (XT.T @ XT).toarray()
        np.fill_diagonal(TC, 0)
        td = 1.0 / np.sqrt(np.maximum(tcnt, 1))
        self.type_cos = TC * td[:, None] * td[None, :]
        self.pop = cnt / max(cnt.max(), 1)
        tot = np.zeros(self.n_types)
        np.add.at(tot, self.item_type, cnt)
        self.share = cnt / np.maximum(tot[self.item_type], 1)
        self.n_baskets = len(baskets)
        return self

    def scores(self, basket: list[int]) -> np.ndarray:
        q = np.zeros(self.n, np.float32)
        q[list(set(basket))] = 1.0
        s = np.asarray(self.item_cos.T @ q).ravel()
        tq = np.zeros(self.n_types)
        for i in set(basket):
            tq[self.item_type[i]] = 1.0
        s = s + self.lam * (tq @ self.type_cos)[self.item_type] * self.share + self.eps * self.pop
        s[list(set(basket))] = -np.inf
        return s

    def recommend(self, basket: list[int], k: int = 10, allowed: np.ndarray | None = None,
                  other_types: bool = True) -> list[int]:
        """Top k products for a basket. `allowed` is a boolean mask (e.g. in stock and listed); with
        `other_types`, products of a type already in the basket are left out (no second milk for a milk)."""
        s = self.scores(basket)
        if allowed is not None:
            s[~allowed] = -np.inf
        if other_types:
            s[np.isin(self.item_type, self.item_type[list(set(basket))])] = -np.inf
        top = np.argsort(-s, kind="stable")[:k]
        return [int(i) for i in top if np.isfinite(s[i]) and s[i] > 0]


def baskets_from_db(conn, max_day: int | None = None, min_day: int | None = None) -> list[list[int]]:
    """Shopper-day purchase baskets from the simulated logs (quickrank.db)."""
    q = ("SELECT s.day, s.user_id, i.product_id FROM impressions i JOIN search_sessions s USING(session_id) "
         "WHERE i.purchased = 1")
    b: dict = defaultdict(list)
    for d, u, p in conn.execute(q):
        if (max_day is None or d <= max_day) and (min_day is None or d >= min_day):
            b[(d, u)].append(int(p))
    return [v for _, v in sorted(b.items())]
