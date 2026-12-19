import numpy as np
import scipy.sparse as sp

from quickrank.ranking.lambdamart import LambdaMART, _pad, ips_pairwise_loss, ndcg_padded
from quickrank.ranking.metrics import mrr_at_k, ndcg_at_k, paired_bootstrap, recall
from quickrank.ranking.propensity import estimate_propensity
from quickrank.retrieval.dense import IVFIndex, contrastive_loss_grad


def _toy(Q=300, L=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(Q * L, 4)).astype(np.float32)
    y = np.clip(np.round(X[:, 0] + 0.3 * rng.normal(size=Q * L)), 0, 3)
    off = np.arange(0, Q * L + 1, L)
    return X, y, off


def test_lambdamart_learns_and_compiled_forest_matches_trees():
    X, y, off = _toy()
    m = LambdaMART(n_trees=30, learning_rate=0.2, max_depth=4, min_samples_leaf=10).fit(X, y, off, log=lambda s: None)
    L = 20
    nd = np.nanmean(ndcg_padded(_pad(m.predict(X), off, L), _pad(y, off, L), _pad(np.ones(len(y)), off, L) > 0))
    rnd = np.nanmean(ndcg_padded(_pad(np.random.default_rng(1).normal(size=len(y)), off, L), _pad(y, off, L),
                                 _pad(np.ones(len(y)), off, L) > 0))
    assert nd > 0.9 and nd > rnd + 0.2
    # compiled (vectorised) predictor == summing sklearn trees with our leaf values
    ref = np.zeros(len(y))
    for tree, lv in m.trees:
        ref += lv[tree.apply(X)]
    np.testing.assert_allclose(m.predict(X), ref, rtol=1e-5, atol=1e-6)
    # round-trips through JSON
    from quickrank.ranking.lambdamart import CompiledForest
    np.testing.assert_allclose(CompiledForest.from_json(m.forest.to_json()).predict(X), ref, rtol=1e-5, atol=1e-6)


def test_lambda_gradients_are_antisymmetric():
    m = LambdaMART()
    S = np.array([[0.1, 0.5, -0.2]])
    Y = np.array([[2.0, 0.0, 1.0]])
    M = np.ones_like(S, dtype=bool)
    lam, hes = m._lambdas(S, Y, M, np.ones_like(S))
    assert abs(lam.sum()) < 1e-12           # every pair pushes +x on one doc and -x on the other
    assert lam[0, 0] > 0 and lam[0, 1] < 0  # best doc pushed up, worst pushed down
    assert (hes >= 0).all()


def test_early_stopping_uses_validation():
    X, y, off = _toy(Q=200)
    Xv, _, offv = _toy(Q=100, seed=5)
    y_noise = np.random.default_rng(3).integers(0, 4, len(Xv)).astype(float)   # labels unrelated to features
    m = LambdaMART(n_trees=200, early_stopping=5, min_samples_leaf=10).fit(
        X, y, off, X_val=Xv, y_val=y_noise, val_offsets=offv, log=lambda s: None)
    assert len(m.trees) < 200


def test_ips_pairwise_loss_prefers_correct_order():
    Y = np.array([[1.0, 0.0]])
    M = np.ones_like(Y, dtype=bool)
    W = np.ones_like(Y)
    assert ips_pairwise_loss(np.array([[2.0, 0.0]]), Y, M, W) < ips_pairwise_loss(np.array([[0.0, 2.0]]), Y, M, W)


def test_metrics():
    gain = np.array([0, 3, 0, 1, 0])
    assert ndcg_at_k(np.array([1, 3, 0]), gain, 10) == 1.0
    assert ndcg_at_k(np.array([0, 2, 4]), gain, 10) == 0.0
    assert np.isnan(ndcg_at_k(np.array([0]), np.zeros(3), 10))
    assert mrr_at_k(np.array([0, 2, 1]), gain) == 1 / 3
    assert recall(np.array([1]), gain) == 1.0
    a = np.zeros(500)
    b = np.full(500, 0.1)
    r = paired_bootstrap(a, b, n_boot=200)
    assert abs(r["delta"] - 0.1) < 1e-9 and r["p_value"] < 0.01


def test_propensity_recovers_eta():
    rng = np.random.default_rng(0)
    n, eta = 20000, 0.8
    ranks = np.tile(np.arange(1, 11), n)
    clicks = rng.random(len(ranks)) < 0.4 * ranks ** -eta
    pm = estimate_propensity(ranks, clicks, n)
    assert abs(pm.eta - eta) < 0.05


def test_two_tower_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    F, D, B, P = 30, 4, 6, 10
    W = rng.normal(size=(F, D))
    Xq = sp.csr_matrix(rng.random((B, F)) * (rng.random((B, F)) < 0.3))
    Xp = sp.csr_matrix(rng.random((P, F)) * (rng.random((P, F)) < 0.3) + 0.01)
    pid = np.array([0, 1, 2, 3, 3, 5])        # includes a duplicate product (masked negative)
    _, g = contrastive_loss_grad(W, Xq, Xp, pid, tau=0.5)
    eps = 1e-6
    for (i, j) in [(0, 0), (3, 2), (17, 1), (29, 3)]:
        Wp, Wm = W.copy(), W.copy()
        Wp[i, j] += eps
        Wm[i, j] -= eps
        num = (contrastive_loss_grad(Wp, Xq, Xp, pid, 0.5)[0] - contrastive_loss_grad(Wm, Xq, Xp, pid, 0.5)[0]) / (2 * eps)
        assert abs(num - g[i, j]) < 1e-5


def test_ivf_full_probe_equals_exact_search():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 16))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    ivf = IVFIndex(nlist=16).build(X)
    q = X[5]
    a, _ = ivf.search(q, 20, nprobe=16)
    b, _ = ivf.exact(q, 20)
    assert list(a) == list(b)
    approx, _ = ivf.search(q, 20, nprobe=2)
    assert approx[0] == 5
