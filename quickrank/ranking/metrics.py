"""Ranking metrics against full-catalog ground truth, plus paired bootstrap CIs."""
from __future__ import annotations

import numpy as np


def dcg(gains: np.ndarray, k: int) -> float:
    g = np.asarray(gains[:k], dtype=np.float64)
    return float(((2.0 ** g - 1.0) / np.log2(np.arange(2, len(g) + 2))).sum())


def ndcg_at_k(ranked_ids: np.ndarray, gain_all: np.ndarray, k: int = 10) -> float:
    """NDCG@k where the ideal ranking is computed over the *whole catalog*, so a
    relevant product the retriever never surfaced still counts against you."""
    ideal = np.sort(gain_all)[::-1][:k]
    idcg = dcg(ideal, k)
    if idcg == 0:
        return float("nan")
    return dcg(gain_all[ranked_ids[:k]], k) / idcg


def mrr_at_k(ranked_ids: np.ndarray, gain_all: np.ndarray, k: int = 10, threshold: int = 3) -> float:
    if not (gain_all >= threshold).any():
        return float("nan")
    g = gain_all[ranked_ids[:k]]
    hit = np.flatnonzero(g >= threshold)
    return 0.0 if len(hit) == 0 else 1.0 / (hit[0] + 1)


def recall(cand_ids: np.ndarray, gain_all: np.ndarray, threshold: int = 3) -> float:
    rel = gain_all >= threshold
    n = rel.sum()
    if n == 0:
        return float("nan")
    return float(rel[cand_ids].sum() / n)


def bootstrap_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean difference b - a with 95% CI and a two-sided bootstrap p-value."""
    ok = ~(np.isnan(a) | np.isnan(b))
    d = b[ok] - a[ok]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"delta": float(d.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "p_value": float(min(1.0, max(p, 1.0 / n_boot))), "n": int(ok.sum())}
