"""A two-tower encoder trained *for retrieval* (find candidates in 1.2M products), separate from the
re-ranking encoder in ranking.py.

Why a second encoder: the re-ranking encoder learns to separate ~20 near-duplicate candidates per query
(mined hard negatives from the same result list). Measured on full-corpus retrieval it found only 24% of
judged Exact products in its top 100, against 46% for BM25. Retrieval needs a different training signal:
many more queries, and negatives that look like the corpus at large (in-batch negatives from a big batch).

Data: ESCI US *large-version* train split (74,888 queries, 970k Exact pairs), minus every query that
appears in the official test split (one overlaps by text) and minus our validation queries.
Model selection: Recall@100 on validation queries against a pool of their judged products plus 300k
random corpus products, so test queries are never used.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from quickrank.models.two_tower import TwoTowerEncoder

log = logging.getLogger("quickrank.esci.retrieval_encoder")


def run(raw: Path, data: Path, out: Path, epochs: int = 3, batch: int = 1024, max_pairs: int | None = None) -> dict:
    t0 = time.time()
    us = pd.read_parquet(raw / "shopping_queries_dataset_examples.parquet",
                         columns=["query_id", "query", "product_id", "product_locale", "esci_label", "large_version",
                                  "split"], filters=[("product_locale", "==", "us"), ("large_version", "==", 1),
                                                     ("split", "==", "train"), ("esci_label", "==", "E")])
    task1 = pd.read_parquet(data / "task1.parquet", columns=["query_id", "query", "product_id", "grade", "subset"])
    banned_text = set(task1[task1.subset.isin(["test", "val"])]["query"].str.lower())
    banned_ids = set(task1[task1.subset.isin(["test", "val"])].query_id)
    tr = us[~us.query_id.isin(banned_ids) & ~us["query"].str.lower().isin(banned_text)].reset_index(drop=True)
    del us
    if max_pairs:
        tr = tr.sample(max_pairs, random_state=0)
    corpus = pd.read_parquet(data / "corpus.parquet")
    text = dict(zip(corpus.product_id, corpus.product_title + " " + corpus.product_brand + " " + corpus.product_color))
    del corpus["product_title"], corpus["product_brand"], corpus["product_color"]
    tr = tr[tr.product_id.isin(text)]

    # validation: val queries' judged Exact products hidden in a 300k-product pool
    va = task1[(task1.subset == "val") & (task1.grade == 3)]
    rng = np.random.default_rng(0)
    pool_ids = pd.Index(pd.concat([pd.Series(va.product_id.unique()),
                                   corpus.product_id.sample(300_000, random_state=0)]).unique())
    pool_text = [text[p] for p in pool_ids]
    rel = va.groupby("query"). product_id.apply(lambda s: set(pool_ids.get_indexer(s))).to_dict()
    vq = list(rel)

    def val_fn(enc: TwoTowerEncoder) -> float:
        P = enc.encode(pool_text, "product", batch=20000).astype(np.float32)
        Q = enc.encode(vq, "query").astype(np.float32)
        idx = faiss.IndexFlatIP(P.shape[1])
        idx.add(P)
        _, I = idx.search(Q, 100)
        return round(float(np.mean([len(rel[q] & set(I[i])) / len(rel[q]) for i, q in enumerate(vq)])), 4)

    enc = TwoTowerEncoder(dim=128, seed=0, threads=2)
    perm = rng.permutation(len(tr))
    q_tr, p_tr = tr["query"].values[perm].tolist(), [text[p] for p in tr.product_id.values[perm]]
    n_q, n_pairs = int(tr.query_id.nunique()), int(len(tr))
    del tr, text
    rep_ = enc.fit(q_tr, p_tr, [None] * n_pairs, epochs=epochs, batch=batch, val_fn=val_fn, patience=1)
    enc.save(out / "retrieval_two_tower.pt")
    rep = {"train_queries": n_q, "train_pairs": n_pairs,
           "excluded_test_or_val_queries": len(banned_ids), "batch": batch, "epochs_run": rep_.epochs,
           "loss_by_epoch": rep_.loss_by_epoch, "val_recall@100_by_epoch": rep_.val_metric_by_epoch,
           "best_epoch": rep_.best_epoch, "val_pool_size": int(len(pool_ids)), "seconds": time.time() - t0}
    (out / "retrieval_encoder_report.json").write_text(json.dumps(rep, indent=2))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/esci_raw")
    ap.add_argument("--data", default="data/esci")
    ap.add_argument("--out", default="artifacts/esci")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-pairs", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    print(json.dumps(run(Path(a.raw), Path(a.data), Path(a.out), a.epochs, max_pairs=a.max_pairs), indent=2))


if __name__ == "__main__":
    main()
