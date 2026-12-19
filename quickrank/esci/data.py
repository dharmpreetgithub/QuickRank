"""Amazon Shopping Queries (ESCI) data preparation — the real-data track.

Source: https://github.com/amazon-science/esci-data (Apache-2.0), Reddy et al. 2022.
We use the US locale. Two derived tables are cached as parquet:

  task1.parquet   query-product pairs of the official Task 1 ("small version"),
                  with product text, official split, and our train/val split.
  corpus.parquet  every US product (1.2M) with title/brand/colour, for
                  full-corpus retrieval experiments.

Our validation split is carved out of the official *train* split by query id
(hash-based, deterministic), so the official test split is touched exactly once,
for the final numbers.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

log = logging.getLogger("quickrank.esci")

LABEL_GRADE = {"E": 3, "S": 2, "C": 1, "I": 0}
# Official Task 1 gains (KDD Cup 2022): E=1.0, S=0.1, C=0.01, I=0, indexed by grade.
OFFICIAL_GAIN = np.array([0.0, 0.01, 0.1, 1.0])
EXPECTED_SHA256 = {"shopping_queries_dataset_examples.parquet":
                   "4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a"}
TEXT_COLS = ["product_title", "product_brand", "product_color", "product_bullet_point", "product_description"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(raw_dir: Path) -> None:
    for name, sha in EXPECTED_SHA256.items():
        got = _sha256(raw_dir / name)
        if got != sha:
            raise ValueError(f"{name}: sha256 {got} does not match the published LFS object {sha}")


def _val_mask(query_ids: pd.Series, frac: float = 0.1) -> np.ndarray:
    h = pd.util.hash_pandas_object(query_ids.astype(np.int64), index=False).values
    return (h % 1000) < int(frac * 1000)


def prepare(raw_dir: str | Path, out_dir: str | Path, locale: str = "us", check: bool = True) -> dict:
    raw, out = Path(raw_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if check:
        verify(raw)
    ex = pd.read_parquet(raw / "shopping_queries_dataset_examples.parquet")
    ex = ex[(ex.product_locale == locale) & (ex.small_version == 1)].copy()
    ex["grade"] = ex.esci_label.map(LABEL_GRADE).astype(np.int8)
    ex["subset"] = np.where(ex.split == "test", "test", np.where(_val_mask(ex.query_id), "val", "train"))

    t = pq.read_table(raw / "shopping_queries_dataset_products.parquet")
    t = t.filter(pc.equal(t["product_locale"], locale))
    prods = t.to_pandas()
    for c in TEXT_COLS:
        prods[c] = prods[c].fillna("").astype(str)
    corpus = prods[["product_id", "product_title", "product_brand", "product_color"]].reset_index(drop=True)
    corpus.to_parquet(out / "corpus.parquet", index=False)

    task1 = ex.merge(prods[["product_id"] + TEXT_COLS], on="product_id", how="left")
    for c in TEXT_COLS:
        task1[c] = task1[c].fillna("")
    task1 = task1[["example_id", "query_id", "query", "product_id", "esci_label", "grade", "split", "subset"]
                  + TEXT_COLS].sort_values(["query_id", "example_id"]).reset_index(drop=True)
    task1.to_parquet(out / "task1.parquet", index=False)
    stats = {"locale": locale, "corpus_products": int(len(corpus)), "task1_pairs": int(len(task1)),
             "queries": task1.groupby("subset").query_id.nunique().to_dict(),
             "pairs": task1.groupby("subset").size().to_dict(),
             "label_share": task1.esci_label.value_counts(normalize=True).round(4).to_dict(),
             "missing_product_text": int((task1.product_title == "").sum())}
    log.info("prepared ESCI: %s", stats)
    return stats


if __name__ == "__main__":
    import argparse
    import json
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", default="data/esci")
    a = ap.parse_args()
    print(json.dumps(prepare(a.raw, a.out), indent=2))
