"""Full-corpus candidate retrieval on ESCI: 1.2M US products, real queries, human labels.

Re-ranking (ranking.py) only orders ~20 pre-selected products per query. Production
search first has to find those candidates in the whole catalog. This experiment
measures that stage:

  lexical   BM25 over title + brand + colour (vectorised sparse index)
  dense     two-tower encoder (trained in ranking.py on train-split labels only)
            served from FAISS: exact inner product, IVF (nprobe sweep) and HNSW
  hybrid    reciprocal-rank fusion of the lexical and dense lists

Relevant = products annotators labelled Exact for that query. ESCI judges only
~20 products per query, so unjudged relevant products exist. Recall@K against
judged Exact items is therefore a conservative estimate, and comparisons
between systems remain fair because every system is scored against the same
judged products.

Run:  python -m quickrank.esci.retrieval --data data/esci --art artifacts/esci
"""
from __future__ import annotations

import argparse
import json
import logging
import resource
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from quickrank.models.two_tower import TwoTowerEncoder
from quickrank.ranking.metrics import bootstrap_ci, paired_bootstrap
from quickrank.retrieval.sparse_bm25 import BM25Index

log = logging.getLogger("quickrank.esci.retrieval")
KS = (10, 100, 1000)


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def recall_at(ranked: np.ndarray, rel: set, k: int) -> float:
    return len(rel.intersection(ranked[:k].tolist())) / len(rel)


def rrf(lists: list[np.ndarray], k: int = 60, depth: int = 1000) -> np.ndarray:
    score: dict[int, float] = {}
    for lst in lists:
        for r, d in enumerate(lst[:depth]):
            score[int(d)] = score.get(int(d), 0.0) + 1.0 / (k + r + 1)
    return np.array(sorted(score, key=score.get, reverse=True), dtype=np.int64)


def run(data: Path, art: Path, n_queries: int | None = None, threads: int = 2, encoder: str = "two_tower.pt",
        tag: str = "", hnsw: bool = True) -> dict:
    faiss.omp_set_num_threads(threads)
    t_all = time.time()
    corpus = pd.read_parquet(data / "corpus.parquet")
    task1 = pd.read_parquet(data / "task1.parquet", columns=["query_id", "query", "product_id", "grade", "subset"])
    row = pd.Series(np.arange(len(corpus)), index=corpus.product_id)
    test = task1[(task1.subset == "test") & (task1.grade == 3)]
    rel = test.groupby("query_id").product_id.apply(lambda s: set(row[s].tolist())).to_dict()
    qtext = test.drop_duplicates("query_id").set_index("query_id")["query"].to_dict()
    qids = sorted(rel)
    if n_queries:
        qids = qids[:n_queries]
    rep: dict = {"corpus_size": int(len(corpus)), "n_queries": len(qids),
                 "judged_exact_per_query": float(np.mean([len(rel[q]) for q in qids]))}
    text = (corpus.product_title + " " + corpus.product_brand + " " + corpus.product_color).tolist()

    # ---- lexical
    t0 = time.time()
    bm = BM25Index().fit(text)
    rep["bm25_build_seconds"] = time.time() - t0
    rep["bm25_vocab"] = int(bm.W.shape[1])
    rep["bm25_nnz"] = int(bm.W.nnz)

    # ---- dense
    enc = TwoTowerEncoder.load(art / encoder, threads=threads)
    rep["encoder"] = encoder
    t0 = time.time()
    P = enc.encode(text, "product", batch=20000).astype(np.float32)
    rep["encode_corpus_seconds"] = time.time() - t0
    Q = enc.encode([qtext[q] for q in qids], "query").astype(np.float32)
    d = P.shape[1]
    flat = faiss.IndexFlatIP(d)
    flat.add(P)
    t0 = time.time()
    quant = faiss.IndexFlatIP(d)
    ivf = faiss.IndexIVFFlat(quant, d, 4096, faiss.METRIC_INNER_PRODUCT)
    sample = P[np.random.default_rng(0).choice(len(P), 200_000, replace=False)]
    ivf.train(sample)
    ivf.add(P)
    rep["ivf_build_seconds"] = time.time() - t0
    if hnsw:
        t0 = time.time()
        hnsw_index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
        hnsw_index.hnsw.efConstruction = 80
        hnsw_index.add(P)
        rep["hnsw_build_seconds"] = time.time() - t0
    rep["peak_rss_gb_after_indexes"] = rss_gb()

    def timed_search(index, k=1000, **params):
        for name, v in params.items():
            if name == "nprobe":
                index.nprobe = v
            elif name == "efSearch":
                index.hnsw.efSearch = v
        lat, out = [], []
        for i in range(len(qids)):          # one query at a time: online latency, not batch throughput
            t = time.perf_counter()
            _, I = index.search(Q[i:i + 1], k)
            lat.append((time.perf_counter() - t) * 1e3)
            out.append(I[0])
        return out, np.array(lat)

    systems, lats = {}, {}
    lat = []
    lex = []
    for q in qids:
        t = time.perf_counter()
        ids, _ = bm.search(qtext[q], 1000)
        lat.append((time.perf_counter() - t) * 1e3)
        lex.append(ids)
    systems["bm25"], lats["bm25"] = lex, np.array(lat)
    systems["dense_exact"], lats["dense_exact"] = timed_search(flat)
    for nprobe in (8, 32, 128):
        systems[f"dense_ivf_nprobe{nprobe}"], lats[f"dense_ivf_nprobe{nprobe}"] = timed_search(ivf, nprobe=nprobe)
    for ef in ((64, 256) if hnsw else ()):
        systems[f"dense_hnsw_ef{ef}"], lats[f"dense_hnsw_ef{ef}"] = timed_search(hnsw_index, efSearch=ef)
    lat = []
    hyb = []
    for a, b in zip(systems["bm25"], systems["dense_ivf_nprobe32"]):   # the configuration that is served
        t = time.perf_counter()
        hyb.append(rrf([a, b]))
        lat.append((time.perf_counter() - t) * 1e3)
    systems["hybrid_rrf_bm25_dense"] = hyb
    lats["hybrid_rrf_bm25_dense"] = lats["bm25"] + lats["dense_ivf_nprobe32"] + np.array(lat)

    per = {}
    for name, lists in systems.items():
        per[name] = {f"recall@{k}": np.array([recall_at(l, rel[q], k) for l, q in zip(lists, qids)]) for k in KS}
    rep["systems"] = {}
    for name in systems:
        rep["systems"][name] = {
            **{m: dict(zip(["mean", "ci_low", "ci_high"], bootstrap_ci(v, n_boot=1000))) for m, v in per[name].items()},
            "latency_ms": {"p50": float(np.percentile(lats[name], 50)), "p95": float(np.percentile(lats[name], 95)),
                           "p99": float(np.percentile(lats[name], 99))}}
    # agreement of approximate indexes with exact dense search (recall of the ANN itself)
    rep["ann_vs_exact_overlap@100"] = {
        name: float(np.mean([len(set(a[:100]) & set(b[:100])) / 100 for a, b in zip(systems[name], systems["dense_exact"])]))
        for name in systems if name.startswith("dense_") and name != "dense_exact"}
    rep["paired_recall@100"] = {
        "hybrid_vs_bm25": paired_bootstrap(per["bm25"]["recall@100"], per["hybrid_rrf_bm25_dense"]["recall@100"]),
        "hybrid_vs_dense": paired_bootstrap(per["dense_exact"]["recall@100"], per["hybrid_rrf_bm25_dense"]["recall@100"]),
        "dense_vs_bm25": paired_bootstrap(per["bm25"]["recall@100"], per["dense_exact"]["recall@100"])}
    rep["peak_rss_gb"] = rss_gb()
    rep["seconds_total"] = time.time() - t_all
    (art / f"retrieval_report{tag}.json").write_text(json.dumps(rep, indent=2))
    return rep


def markdown(rep: dict) -> str:
    lines = [f"Corpus: {rep['corpus_size']:,} US products; {rep['n_queries']:,} test queries; "
             f"{rep['judged_exact_per_query']:.1f} judged Exact products per query.", "",
             "| System | Recall@10 | Recall@100 (95% CI) | Recall@1000 | p50 ms | p99 ms |", "|---|---|---|---|---|---|"]
    for name, m in rep["systems"].items():
        r = m["recall@100"]
        lines.append(f"| `{name}` | {m['recall@10']['mean']:.4f} | {r['mean']:.4f} ({r['ci_low']:.4f}-{r['ci_high']:.4f}) | "
                     f"{m['recall@1000']['mean']:.4f} | {m['latency_ms']['p50']:.2f} | {m['latency_ms']['p99']:.2f} |")
    lines += ["", "| ANN index | top-100 overlap with exact search |", "|---|---|"]
    for k, v in rep["ann_vs_exact_overlap@100"].items():
        lines.append(f"| `{k}` | {v:.4f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/esci")
    ap.add_argument("--art", default="artifacts/esci")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--encoder", default="two_tower.pt")
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-hnsw", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    rep = run(Path(a.data), Path(a.art), a.n, encoder=a.encoder, tag=a.tag, hnsw=not a.no_hnsw)
    md = markdown(rep)
    (Path(a.art) / f"retrieval_report{a.tag}.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
