"""Compare a query-time retrieval setting against the shipped one on the held-out simulated sessions.

    python scripts/eval_search_variant.py --art <dir with quickcommerce/sim/hidden_truth.joblib> --k-cat 300

Same 5,000 test sessions (seed 0) and the same labels as quickrank/evaluate.py; only the shipped system
("quickrank": IPW LambdaMART + stock filter) is run, once with the release's retrieval settings and once with
the variant. Reports NDCG@10 overall and per query form, candidate recall, paired bootstrap and per-query
latency (p50/p95, this machine). No model is retrained.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

from quickrank.artifacts import load_bundle
from quickrank.data.simulator import intent_of
from quickrank.ranking.metrics import ndcg_at_k, paired_bootstrap, recall


def run(eng, world, test, k_cat, k_out, depth, category_only=False, romanize=False):
    eng.qu.romanize = romanize
    r_old = (eng.retriever.k_cat, eng.rerank_depth)
    base_kcat, base_depth = r_old
    nd, rc, ms = [], [], []
    stock_cache = {}
    for r in test.itertuples(index=False):
        key = (r.day, r.store_id)
        if key not in stock_cache:
            stock_cache[key] = world.in_stock(*key)
        stock = stock_cache[key]
        gain = world.session_gain(intent_of(r._asdict()), r.user_id, stock)
        t = time.perf_counter()
        pq = eng.qu.parse(r.query)
        on = pq.category_id is not None or not category_only
        eng.retriever.k_cat, eng.rerank_depth = (k_cat, depth) if on else (base_kcat, base_depth)
        cand = eng.retriever.retrieve(pq, k_out=k_out if on else 200)
        res = eng.search(r.query, r.user_id, stock, k=200, mode="ltr", oos_policy="filter", candidates=cand, parsed=pq)
        ms.append((time.perf_counter() - t) * 1e3)
        nd.append(ndcg_at_k(np.asarray(res.ids, np.int64), gain, 10))
        rc.append(recall(np.asarray(cand.ids, np.int64), gain))
    eng.retriever.k_cat, eng.rerank_depth = r_old
    return np.array(nd), np.array(rc), np.array(ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", required=True)
    ap.add_argument("--k-cat", type=int, default=60)
    ap.add_argument("--k-out", type=int, default=200)
    ap.add_argument("--rerank-depth", type=int, default=60)
    ap.add_argument("--romanize", action="store_true", help="variant: romanisation variants + compound joining "
                    "in query understanding (the baseline runs without them, as artifacts-v2 was evaluated)")
    ap.add_argument("--category-only", action="store_true", help="apply the variant only to queries with a category")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--days", type=int, nargs=2, default=None, help="other days than the release's test days")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    art = Path(a.art)
    hidden = joblib.load(art / "sim" / "hidden_truth.joblib")
    world, sessions = hidden["world"], hidden["sessions"]
    td = a.days or json.loads((art / "pipeline_report.json").read_text())["config"]["test_days"]
    test = sessions[(sessions.day >= td[0]) & (sessions.day <= td[1])]
    test = test.sample(min(a.n, len(test)), random_state=0).sort_values("session_id")
    b = load_bundle(art)
    eng = b.engine
    base_kcat, base_depth = eng.retriever.k_cat, eng.rerank_depth
    base = run(eng, world, test, base_kcat, 200, base_depth, romanize=False)
    var = run(eng, world, test, a.k_cat, a.k_out, a.rerank_depth, a.category_only, romanize=a.romanize)
    forms = test.i_form.to_numpy()
    out = {"n_sessions": int(len(test)), "baseline": {"k_cat": base_kcat, "k_out": 200, "rerank_depth": base_depth},
           "variant": {"k_cat": a.k_cat, "k_out": a.k_out, "rerank_depth": a.rerank_depth,
                       "category_only": a.category_only, "romanize": a.romanize}, "by_form": {}}
    for name, (nd, rc, ms) in (("baseline", base), ("variant", var)):
        out[name].update({"ndcg@10": float(nd.mean()), "recall": float(rc.mean()),
                          "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95))})
    out["paired"] = paired_bootstrap(base[0], var[0])
    for f in sorted(set(forms)):
        m = forms == f
        out["by_form"][f] = {"n": int(m.sum()), "baseline": float(base[0][m].mean()), "variant": float(var[0][m].mean()),
                             "recall_baseline": float(base[1][m].mean()), "recall_variant": float(var[1][m].mean()),
                             "paired": paired_bootstrap(base[0][m], var[0][m])}
    txt = json.dumps(out, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
