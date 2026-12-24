"""Check that LiteCatalogEngine (Streamlit demo) returns the same results as CatalogEngine (FastAPI).

Usage: python scripts/compare_lite.py --catalog DIR --data data/esci [--k 20] [--n-e2e 2000] [--out report.json]

For every ESCI test query: compares the ordered top-k product lists and scores, then recomputes the
end-to-end NDCG@10 (official ESCI gains, unjudged = irrelevant, same as build_serving.end_to_end) for both
engines on the first n-e2e query ids. Loads one engine at a time to keep memory bounded.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from quickrank.esci.data import OFFICIAL_GAIN as GAIN  # noqa: E402  (I, C, S, E = 0, 0.01, 0.1, 1)


def run(engine, queries, k):
    out, lat = {}, []
    for q in queries:
        t0 = time.perf_counter()
        r = engine.search(q, k=k)
        lat.append((time.perf_counter() - t0) * 1e3)
        out[q] = [(h["product_id"], h["score"]) for h in r["results"]]
    return out, lat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--data", default="data/esci")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--n-e2e", type=int, default=2000)
    ap.add_argument("--out")
    a = ap.parse_args()
    t1 = pd.read_parquet(Path(a.data) / "task1.parquet", columns=["query_id", "query", "product_id", "grade", "subset"])
    test = t1[t1.subset == "test"]
    queries = test.drop_duplicates("query_id")["query"].drop_duplicates().tolist()

    from quickrank.serving.catalog_engine import CatalogEngine
    eng = CatalogEngine.load(a.catalog)
    full, lat_full = run(eng, queries, a.k)
    del eng
    gc.collect()
    from quickrank.serving.catalog_lite import LiteCatalogEngine
    lite, lat_lite = run(LiteCatalogEngine(a.catalog), queries, a.k)

    same = sum(1 for q in queries if [p for p, _ in full[q]] == [p for p, _ in lite[q]])
    diffs = [abs(s1 - s2) for q in queries for (_, s1), (_, s2) in zip(full[q], lite[q])]

    judged = {q: dict(zip(g.product_id, g.grade)) for q, g in test.groupby("query_id")}
    qtext = test.drop_duplicates("query_id").set_index("query_id")["query"].to_dict()
    disc = 1.0 / np.log2(np.arange(2, 12))
    ndcg = {"full": [], "lite": []}
    for qid in sorted(judged)[:a.n_e2e]:
        lab = judged[qid]
        ideal = np.sort(GAIN[np.array(list(lab.values()))])[::-1][:10]
        idcg = (ideal * disc[: len(ideal)]).sum()
        for name, res in (("full", full), ("lite", lite)):
            g = np.array([GAIN[lab[p]] if p in lab else 0.0 for p, _ in res[qtext[qid]][:10]])
            ndcg[name].append((g * disc[: len(g)]).sum() / idcg if idcg > 0 else np.nan)
    rep = {"queries": len(queries), "k": a.k,
           "identical_ordered_topk": same, "identical_share": same / len(queries),
           "max_abs_score_diff": float(max(diffs, default=0.0)),
           "e2e_ndcg@10": {"n_queries": len(ndcg["full"]), "fastapi_engine": float(np.nanmean(ndcg["full"])),
                           "lite_engine": float(np.nanmean(ndcg["lite"]))},
           "latency_ms_p50": {"fastapi_engine": float(np.percentile(lat_full, 50)),
                              "lite_engine": float(np.percentile(lat_lite, 50))},
           "latency_ms_p95": {"fastapi_engine": float(np.percentile(lat_full, 95)),
                              "lite_engine": float(np.percentile(lat_lite, 95))}}
    print(json.dumps(rep, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
