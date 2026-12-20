"""Build the deployable real-catalog index and train the serving ranker, then evaluate the whole pipeline.

Outputs (in --out): catalog.parquet, bm25.joblib, product_vectors.npy, faiss_ivf.index,
two_tower.pt, serving_ranker.txt, serving_report.json.

The serving ranker uses only features that can be computed from the deployed index
(title, brand, colour, embeddings): `catalog_engine.serving_features`. It is trained
on Task 1 train pairs, early-stopped on validation pairs, and reported on the test
split, so its quality is known separately from the research model in ranking.py.

End-to-end evaluation (test queries): retrieve from 1.2M products, fuse, re-rank,
then score the top 10 against judged labels (unjudged products count as
irrelevant, so the number is conservative).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import faiss
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from quickrank.esci.data import OFFICIAL_GAIN
from quickrank.esci.ranking import LGB_PARAMS, evaluate
from quickrank.models.two_tower import TwoTowerEncoder
from quickrank.ranking.metrics import bootstrap_ci, paired_bootstrap
from quickrank.retrieval.sparse_bm25 import BM25Index
from quickrank.serving.catalog_engine import SERVING_FEATURES, CatalogEngine, serving_features

log = logging.getLogger("quickrank.esci.build_serving")


def run(data: Path, model_dir: Path, out: Path, nlist: int = 4096, nprobe: int = 32) -> dict:
    t_all = time.time()
    out.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_parquet(data / "corpus.parquet")
    corpus.to_parquet(out / "catalog.parquet", index=False)
    task1 = pd.read_parquet(data / "task1.parquet", columns=["query_id", "query", "product_id", "grade", "subset"])
    row = pd.Series(np.arange(len(corpus)), index=corpus.product_id)
    text = (corpus.product_title + " " + corpus.product_brand + " " + corpus.product_color).tolist()
    rep: dict = {"corpus_size": int(len(corpus)), "nlist": nlist, "nprobe": nprobe}

    t0 = time.time()
    bm = BM25Index().fit(text)
    joblib.dump(bm, out / "bm25.joblib")          # CSC copy is rebuilt at load time (~1 s), not shipped
    rep["bm25_seconds"] = time.time() - t0
    for name in ("two_tower.pt", "retrieval_two_tower.pt"):     # float16 in the deployable bundle
        TwoTowerEncoder.load(model_dir / name).save(out / name, half=True)
    enc = TwoTowerEncoder.load(out / "two_tower.pt", threads=2)                 # re-ranking feature
    ret = TwoTowerEncoder.load(out / "retrieval_two_tower.pt", threads=2)       # candidate generation
    t0 = time.time()
    P_rerank = enc.encode(text, "product", batch=20000).astype(np.float16)
    np.save(out / "rerank_product_vectors_f16.npy", P_rerank)
    P = ret.encode(text, "product", batch=20000).astype(np.float32)
    rep["encode_seconds"] = time.time() - t0
    t0 = time.time()
    quant = faiss.IndexFlatIP(P.shape[1])
    ivf = faiss.IndexIVFFlat(quant, P.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(P[np.random.default_rng(0).choice(len(P), 200_000, replace=False)])
    ivf.add(P)
    faiss.write_index(ivf, str(out / "faiss_ivf.index"))
    rep["ivf_seconds"] = time.time() - t0

    # ---- serving ranker on deployable features
    titles = corpus.product_title.str.lower().values
    brands = corpus.product_brand.str.lower().values

    def feats(df):
        uq = df["query"].unique().tolist()
        qv = dict(zip(uq, enc.encode(uq, "query")))
        Q = np.stack([qv[q] for q in df["query"]])
        return serving_features(df["query"].tolist(), row[df.product_id].values, bm, Q, P_rerank, titles, brands)
    parts = {s: task1[task1.subset == s].reset_index(drop=True) for s in ("train", "val", "test")}
    X = {s: feats(d) for s, d in parts.items()}
    # training pairs: replace the in-sample dense score with the cross-fitted one from ranking.py,
    # otherwise the ranker over-trusts it (the stacking leakage measured in ranking_report.json)
    oof = pd.read_parquet(model_dir / "oof_two_tower_train.parquet")
    m = parts["train"].merge(oof, on=["query_id", "product_id"], how="left")
    assert m.two_tower_cos_oof.notna().all() and len(m) == len(parts["train"])
    X["train"][:, SERVING_FEATURES.index("two_tower_cos")] = m.two_tower_cos_oof.values
    g = {s: d.groupby("query_id", sort=False).size().values for s, d in parts.items()}
    dtr = lgb.Dataset(X["train"], parts["train"].grade.values, group=g["train"], feature_name=SERVING_FEATURES)
    dva = lgb.Dataset(X["val"], parts["val"].grade.values, group=g["val"], reference=dtr)
    booster = lgb.train(LGB_PARAMS, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    booster.save_model(str(out / "serving_ranker.txt"), num_iteration=booster.best_iteration)
    s_test = booster.predict(X["test"], num_iteration=booster.best_iteration)
    m = evaluate(parts["test"], s_test)
    rep["serving_ranker"] = {"trees": booster.best_iteration, "features": SERVING_FEATURES,
                             "test": {k: dict(zip(["mean", "ci_low", "ci_high"], bootstrap_ci(v, n_boot=1000)))
                                      for k, v in m.items()}}
    rep["build_seconds"] = time.time() - t_all
    (out / "serving_report.json").write_text(json.dumps(rep, indent=2))
    return rep


def end_to_end(data: Path, out: Path, n_e2e: int = 2000) -> dict:
    """Separate step so it runs with only the serving engine in memory (in one process with the
    builder's copies it exceeded the 7 GB limit)."""
    rep = json.loads((out / "serving_report.json").read_text())
    eng = CatalogEngine.load(out)
    corpus_ids = eng.corpus.product_id
    row = pd.Series(np.arange(len(corpus_ids)), index=corpus_ids)
    task1 = pd.read_parquet(data / "task1.parquet", columns=["query_id", "query", "product_id", "grade", "subset"])
    test = task1[task1.subset == "test"]
    judged = {q: dict(zip(row[gr.product_id].values, gr.grade.values)) for q, gr in test.groupby("query_id")}
    qtext = test.drop_duplicates("query_id").set_index("query_id")["query"].to_dict()
    qids = sorted(judged)[:n_e2e]
    disc = 1.0 / np.log2(np.arange(2, 12))
    res = {"retrieval_only_rrf": {"ndcg@10": [], "exact_in_top10": []},
           "retrieval_plus_lgbm_rerank": {"ndcg@10": [], "exact_in_top10": []}}
    lat = []
    for q in qids:
        lab = judged[q]
        ideal = np.sort(OFFICIAL_GAIN[np.array(list(lab.values()))])[::-1][:10]
        idcg = (ideal * disc[: len(ideal)]).sum()
        t0 = time.perf_counter()
        r = eng.search(qtext[q], k=10)
        lat.append((time.perf_counter() - t0) * 1e3)
        lex, _ = eng.bm25.search(qtext[q], 200)
        _, I = eng.index.search(eng.retrieval_encoder.encode([qtext[q]], "query").astype(np.float32), 200)
        from quickrank.serving.catalog_engine import rrf
        fused, _ = rrf([("bm25", lex), ("dense", I[0][I[0] >= 0])])
        reranked = row[[h["product_id"] for h in r["results"]]].values
        for name, ids in [("retrieval_only_rrf", fused[:10]), ("retrieval_plus_lgbm_rerank", reranked[:10])]:
            gains = np.array([OFFICIAL_GAIN[lab[i]] if i in lab else 0.0 for i in ids])
            res[name]["ndcg@10"].append((gains * disc[: len(gains)]).sum() / idcg if idcg > 0 else np.nan)
            n_exact = sum(1 for v in lab.values() if v == 3)
            res[name]["exact_in_top10"].append(sum(1 for i in ids if lab.get(i) == 3) / min(n_exact, 10) if n_exact else np.nan)
    rep["end_to_end"] = {"n_queries": len(qids), "note": "unjudged products count as irrelevant (conservative)",
                         **{name: {k: dict(zip(["mean", "ci_low", "ci_high"], bootstrap_ci(np.array(v, float), n_boot=1000)))
                                   for k, v in d.items()} for name, d in res.items()},
                         "rerank_vs_retrieval_ndcg@10": paired_bootstrap(np.array(res["retrieval_only_rrf"]["ndcg@10"]),
                                                                         np.array(res["retrieval_plus_lgbm_rerank"]["ndcg@10"])),
                         "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                                        "p99": float(np.percentile(lat, 99))}}
    (out / "serving_report.json").write_text(json.dumps(rep, indent=2))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/esci")
    ap.add_argument("--models", default="artifacts/esci")
    ap.add_argument("--out", default="artifacts/catalog")
    ap.add_argument("--n-e2e", type=int, default=2000)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    ap.add_argument("--e2e-only", action="store_true")
    a = ap.parse_args()
    if not a.e2e_only:
        rep = run(Path(a.data), Path(a.models), Path(a.out))
    if a.n_e2e > 0:     # --n-e2e 0: build only (run the evaluation in a fresh process to bound memory)
        rep = end_to_end(Path(a.data), Path(a.out), a.n_e2e)
    print(json.dumps({k: v for k, v in rep.items() if k in ("serving_ranker", "end_to_end")}, indent=2)[:3000])


if __name__ == "__main__":
    main()
