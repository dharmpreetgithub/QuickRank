"""Unit tests for the real-data (ESCI) components, on small synthetic fixtures in the official layout."""
import numpy as np
import pandas as pd
import pytest

from quickrank.esci.data import OFFICIAL_GAIN, prepare
from quickrank.esci.ranking import list_metrics
from quickrank.models.two_tower import Featurizer, TwoTowerEncoder
from quickrank.retrieval.sparse_bm25 import BM25Index
from quickrank.serving.catalog_engine import SERVING_FEATURES, rrf, serving_features

DOCS = ["usb c fast charger 30w", "garden hose 50 ft green", "wireless optical mouse black",
        "usb c cable braided", "yoga mat thick", "fast charging power bank usb c"]


def brute_bm25(docs, q, k1=1.2, b=0.75):
    toks = [d.split() for d in docs]
    n, avg = len(docs), np.mean([len(t) for t in toks])
    out = []
    for t in toks:
        s = 0.0
        for w in set(q.split()):
            df = sum(w in x for x in toks)
            if df == 0:
                continue
            idf = np.log1p((n - df + 0.5) / (df + 0.5))
            tf = t.count(w)
            s += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(t) / avg))
        out.append(s)
    return np.array(out)


def test_sparse_bm25_matches_brute_force_and_search_order():
    idx = BM25Index().fit(DOCS)
    for q in ["usb c charger", "green hose", "mouse"]:
        got = idx.score_pairs([q] * len(DOCS), np.arange(len(DOCS)))
        np.testing.assert_allclose(got, brute_bm25(DOCS, q), rtol=1e-5)
        ids, scores = idx.search(q, 3)
        assert list(ids) == list(np.argsort(-brute_bm25(DOCS, q), kind="stable")[: len(ids)])
        assert np.all(np.diff(scores) <= 1e-6)
    cov = idx.coverage_pairs(["usb c charger"] * 2, np.array([0, 4]), np.array([3, 3]))
    np.testing.assert_allclose(cov, [1.0, 0.0])
    assert len(idx.search("zzzz", 5)[0]) == 0


def test_official_metric_uses_kdd_gains():
    grades = np.array([3, 0, 2, 1])            # E, I, S, C
    perfect = list_metrics(grades, np.array([4.0, 1.0, 3.0, 2.0]))
    assert perfect["ndcg"] == pytest.approx(1.0) and perfect["mrr@10"] == 1.0
    worst = list_metrics(grades, np.array([1.0, 4.0, 2.0, 3.0]))
    disc = 1 / np.log2(np.arange(2, 6))
    gains = OFFICIAL_GAIN[np.array([0, 1, 2, 3])]
    ideal = OFFICIAL_GAIN[np.array([3, 2, 1, 0])]
    assert worst["ndcg"] == pytest.approx((gains * disc).sum() / (ideal * disc).sum())
    assert worst["mrr@10"] == pytest.approx(1 / 4)
    assert np.isnan(list_metrics(np.array([0, 0]), np.array([1.0, 2.0]))["ndcg"])


def test_featurizer_is_deterministic_and_typo_tolerant():
    f = Featurizer(2 ** 12, 2 ** 12)
    a, b = f.transform(["wireless earbuds"]), f.transform(["wireless earbuds"])
    assert (a != b).nnz == 0
    norms = np.sqrt(np.asarray(f.transform(DOCS).multiply(f.transform(DOCS)).sum(1)).ravel())
    np.testing.assert_allclose(norms, 1.0, rtol=1e-5)
    typo = f.transform(["wireles earbud"]).dot(a.T).toarray()[0, 0]
    other = f.transform(["garden hose"]).dot(a.T).toarray()[0, 0]
    assert typo > 0.3 > other


def test_two_tower_learns_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    nouns = ["charger", "mouse", "hose", "mat", "cable", "bank", "lamp", "kettle"]
    qs, ps = [], []
    for _ in range(600):
        n = nouns[rng.integers(len(nouns))]
        qs.append(f"best {n}")
        ps.append(f"premium {n} for home")
    enc = TwoTowerEncoder(dim=16, seed=0, threads=1)
    enc.feat = Featurizer(2 ** 12, 2 ** 12)
    from quickrank.models.two_tower import TwoTower
    enc.model = TwoTower(enc.feat.dim, 16)
    rep = enc.fit(qs, ps, [None] * len(qs), epochs=3, batch=64)
    assert rep.loss_by_epoch[-1] < rep.loss_by_epoch[0]
    q = enc.encode(["best kettle"], "query")
    p = enc.encode(["premium kettle for home", "premium hose for home"], "product")
    assert (q @ p.T)[0, 0] > (q @ p.T)[0, 1]
    enc.save(tmp_path / "m.pt")
    enc2 = TwoTowerEncoder.load(tmp_path / "m.pt")
    np.testing.assert_allclose(enc2.encode(["best kettle"], "query"), q, atol=1e-6)


def test_serving_features_and_rrf():
    idx = BM25Index().fit(DOCS)
    titles = np.array([d.lower() for d in DOCS])
    brands = np.array(["anker", "", "logi", "anker", "", "mi"])
    rows = np.array([0, 1])
    q = np.ones((2, 4), np.float32) / 2
    p = np.ones((len(DOCS), 4), np.float16) / 2
    X = serving_features(["anker usb c charger 30w"] * 2, rows, idx, q, p, titles, brands)
    assert X.shape == (2, len(SERVING_FEATURES))
    f = dict(zip(SERVING_FEATURES, X[0]))
    assert f["brand_in_query"] == 1 and f["num_match"] == 1 and f["q_cov_title"] == pytest.approx(4 / 5)
    assert X[0, 0] > X[1, 0]
    ids, src = rrf([("bm25", np.array([5, 1, 2])), ("dense", np.array([1, 7]))])
    assert ids[0] == 1 and set(src[1]) == {"bm25", "dense"} and src[7] == ["dense"]


def test_prepare_builds_disjoint_splits(tmp_path):
    rows, prods = [], []
    for qid in range(60):
        split = "test" if qid >= 45 else "train"
        for j, lab in enumerate("ESCI"):
            pid = f"P{qid}_{j}"
            rows.append(dict(example_id=len(rows), query=f"query {qid}", query_id=qid, product_id=pid,
                             product_locale="us", esci_label=lab, small_version=1, large_version=1, split=split))
            prods.append(dict(product_id=pid, product_title=f"title {qid} {j}", product_description=None,
                              product_bullet_point="", product_brand="b", product_color="", product_locale="us"))
    pd.DataFrame(rows).to_parquet(tmp_path / "shopping_queries_dataset_examples.parquet")
    pd.DataFrame(prods).to_parquet(tmp_path / "shopping_queries_dataset_products.parquet")
    stats = prepare(tmp_path, tmp_path / "out", check=False)
    t = pd.read_parquet(tmp_path / "out" / "task1.parquet")
    assert stats["task1_pairs"] == 240 and set(t.grade) == {0, 1, 2, 3}
    by = t.groupby("query_id").subset.nunique()
    assert (by == 1).all()                                       # a query never straddles subsets
    assert set(t[t.query_id >= 45].subset) == {"test"}
    assert (t.product_description == "").all()                   # missing text normalised
