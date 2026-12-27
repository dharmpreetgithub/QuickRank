"""The ranking metrics behind every reported number, checked against an independent implementation."""
import numpy as np
import pytest
from sklearn.metrics import ndcg_score

from quickrank.ranking.metrics import mrr_at_k, ndcg_at_k, paired_bootstrap, recall


def test_ndcg_matches_scikit_learn_with_exponential_gains():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(20, 200))
        gain = rng.integers(0, 5, n).astype(float)
        if gain.max() == 0:
            continue
        scores = rng.normal(size=n)
        assert ndcg_at_k(np.argsort(-scores), gain, 10) == pytest.approx(ndcg_score([2 ** gain - 1], [scores], k=10),
                                                                          abs=1e-12)


def test_ideal_is_over_the_whole_catalogue():
    gain = np.zeros(100)
    gain[[3, 50]] = 3
    assert ndcg_at_k(np.array([3, 50, 1]), gain, 10) == pytest.approx(1.0)
    assert ndcg_at_k(np.array([3, 1, 2]), gain, 10) < 1.0          # never retrieving item 50 is penalised
    assert np.isnan(ndcg_at_k(np.array([1, 2]), np.zeros(10), 10))  # no relevant item: excluded, not 0 or 1
    assert mrr_at_k(np.array([1, 3]), gain, 10) == 0.5 and recall(np.array([3, 7]), gain) == 0.5


def test_paired_bootstrap_detects_a_real_shift_and_not_noise():
    rng = np.random.default_rng(1)
    a = rng.normal(0.8, 0.1, 5000)
    shifted = paired_bootstrap(a, a + 0.01 + rng.normal(0, 0.01, 5000))
    assert shifted["ci_low"] > 0 and shifted["p_value"] <= 0.001
    noise = paired_bootstrap(a, a + rng.normal(0, 0.01, 5000))
    assert noise["ci_low"] < 0 < noise["ci_high"] and noise["p_value"] > 0.05
