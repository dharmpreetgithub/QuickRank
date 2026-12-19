"""Adapter for the Amazon Shopping Queries dataset (ESCI, Reddy et al. 2022) — real human relevance labels.

Lets the retrieval/ranking components be evaluated on real e-commerce queries
instead of the simulator. Implements Task 1 ("query-product ranking"): for each
query, re-rank its labelled products and score NDCG with
E(xact)=3, S(ubstitute)=2, C(omplement)=1, I(rrelevant)=0.

Data (not bundled; ~2 GB, Apache-2.0): https://github.com/amazon-science/esci-data
  shopping_queries_dataset_examples.parquet
  shopping_queries_dataset_products.parquet
Reading parquet needs `pyarrow`. CSV exports with the same columns also work.

  python -m quickrank.data.esci --dir /path/to/esci --locale us --max-queries 5000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quickrank.ranking.metrics import bootstrap_ci, ndcg_at_k
from quickrank.retrieval.bm25 import BM25F
from quickrank.retrieval.dense import DenseEncoder
from quickrank.text.normalize import normalize, tokenize

GAIN = {"E": 3, "S": 2, "C": 1, "I": 0}


def _read(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load(directory: Path, locale: str = "us", split: str = "test", max_queries: int | None = None, seed: int = 0):
    d = Path(directory)
    ex = _read(next(d.glob("shopping_queries_dataset_examples.*")))
    pr = _read(next(d.glob("shopping_queries_dataset_products.*")))
    ex = ex[(ex.product_locale == locale) & (ex.split == split)]
    if "small_version" in ex:
        ex = ex[ex.small_version == 1]
    if max_queries:
        qids = ex.query_id.drop_duplicates().sample(frac=1.0, random_state=seed).head(max_queries)
        ex = ex[ex.query_id.isin(qids)]
    pr = pr[pr.product_locale == locale].drop_duplicates("product_id")
    ex = ex.merge(pr[["product_id", "product_title", "product_brand"]], on="product_id", how="left")
    ex["product_title"] = ex.product_title.fillna("")
    ex["product_brand"] = ex.product_brand.fillna("")
    ex["gain"] = ex.esci_label.map(GAIN).astype(int)
    return ex


def evaluate(ex: pd.DataFrame, dim: int = 128) -> dict:
    prods = ex.drop_duplicates("product_id").reset_index(drop=True)
    pos = {p: i for i, p in enumerate(prods.product_id)}
    frame = pd.DataFrame({"title": prods.product_title, "brand": prods.product_brand,
                          "type_display": "", "variant": "", "category_display": ""})
    bm25 = BM25F(frame, fields={"title": (1.0, 0.75), "brand": (1.5, 0.0)})
    enc = DenseEncoder(dim).fit_lsa([normalize(t) for t in prods.product_title] + ex["query"].unique().tolist())
    pv = enc.encode(prods.product_title.tolist())
    res = {"bm25": [], "dense_lsa": [], "hybrid_rrf": [], "random": []}
    rng = np.random.default_rng(0)
    for _, g in ex.groupby("query_id"):
        idx = np.array([pos[p] for p in g.product_id])
        gain_local = g.gain.values
        if gain_local.max() == 0:
            continue
        q = g["query"].iloc[0]
        bm = bm25.score(tokenize(q))[idx]
        de = pv[idx] @ enc.encode([q])[0]
        r_bm = np.argsort(np.argsort(-bm, kind="stable"))
        r_de = np.argsort(np.argsort(-de, kind="stable"))
        rrf = 1 / (60 + r_bm + 1) + 1 / (60 + r_de + 1)
        local = np.arange(len(idx))
        for name, s in [("bm25", bm), ("dense_lsa", de), ("hybrid_rrf", rrf), ("random", rng.random(len(idx)))]:
            res[name].append(ndcg_at_k(local[np.argsort(-s, kind="stable")], gain_local, 10))
    out = {"n_queries": len(res["bm25"])}
    for k, v in res.items():
        m, lo, hi = bootstrap_ci(np.array(v), n_boot=1000)
        out[k] = {"ndcg@10": m, "ci95": [lo, hi]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--locale", default="us")
    ap.add_argument("--max-queries", type=int, default=5000)
    ap.add_argument("--out", default="artifacts/esci_report.json")
    a = ap.parse_args()
    rep = evaluate(load(Path(a.dir), a.locale, max_queries=a.max_queries))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
