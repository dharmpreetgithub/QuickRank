"""Position-bias (examination propensity) estimation from randomised traffic.

A small slice of search traffic has its top-N results uniformly shuffled. Under
the shuffle, the expected relevance at every position is identical, so
CTR(k) / CTR(1) is an unbiased estimate of the relative examination
probability p(k). A power law p(k) = k^-eta is then fitted (weighted least
squares in log space) to extrapolate below the randomised window and to smooth
noise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PropensityModel:
    eta: float
    raw: np.ndarray            # empirical relative CTR for positions 1..N
    n_sessions: int

    def p(self, rank: np.ndarray) -> np.ndarray:
        return np.asarray(rank, dtype=np.float64) ** (-self.eta)


def estimate_propensity(ranks: np.ndarray, clicks: np.ndarray, n_sessions: int, window: int = 10) -> PropensityModel:
    """ranks: 1-based positions of impressions from randomised sessions; clicks: 0/1."""
    m = ranks <= window
    imp = np.bincount(ranks[m], minlength=window + 1)[1:]
    clk = np.bincount(ranks[m], weights=clicks[m].astype(float), minlength=window + 1)[1:]
    ctr = clk / np.maximum(imp, 1)
    rel = ctr / max(ctr[0], 1e-9)
    k = np.arange(1, window + 1)
    ok = rel > 0
    # weight by click count: the variance of log(ctr) is roughly 1/clicks
    w = np.sqrt(np.maximum(clk[ok], 1))
    A = np.log(k[ok])[:, None] * w[:, None]
    b = np.log(rel[ok]) * w
    eta = float(-np.linalg.lstsq(A, b, rcond=None)[0][0])
    return PropensityModel(eta=eta, raw=rel, n_sessions=n_sessions)
