"""Offline evaluation on held-out days against the simulator's ground truth.

Every system answers the same test sessions. Labels are the hidden session
gains over the *entire catalog* (relevance x buyable-now x dietary fit +
favourite-brand bonus), so retrieval misses, out-of-stock results and
ignored preferences all cost NDCG.

Run:  python -m quickrank.evaluate --art artifacts
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from quickrank.artifacts import load_bundle, lsa_retriever
from quickrank.data.simulator import intent_of
from quickrank.ranking.features import FEATURE_GROUPS, FEATURE_NAMES
from quickrank.ranking.metrics import bootstrap_ci, mrr_at_k, ndcg_at_k, paired_bootstrap, recall
from quickrank.text.query_understanding import QueryUnderstanding

log = logging.getLogger("quickrank.evaluate")

SYSTEMS = [
    ("v0_production", "BM25F + sales blend, synonym lexicon only, stock-blind (logging policy, days 0-9)"),
    ("bm25_qu", "BM25F with full query understanding (retrieval only)"),
    ("dense_lsa", "Dense retrieval, untuned LSA encoder (retrieval only)"),
    ("dense_two_tower", "Dense retrieval, two-tower encoder fine-tuned on clicks (retrieval only)"),
    ("hybrid_rrf", "BM25F + two-tower + category channel, RRF fusion, stock-blind"),
    ("v1_hybrid_instock", "Hybrid RRF with out-of-stock filtered (logging policy, days 10-23)"),
    ("ltr_clicks_naive", "LambdaMART on raw clicks (position-biased) + stock filter"),
    ("ltr_ipw_no_personalization", "IPW LambdaMART without user features (ablation) + stock filter"),
    ("quickrank", "IPW LambdaMART + stock filter: the shipped configuration"),
    ("ltr_oracle_labels", "LambdaMART trained on true labels + stock filter (ceiling, not deployable)"),
]


def run(art: Path, n_eval: int = 5000, seed: int = 0) -> dict:
    t0 = time.time()
    hidden = joblib.load(art / "sim" / "hidden_truth.joblib")
    world, sessions = hidden["world"], hidden["sessions"]
    report = json.loads((art / "pipeline_report.json").read_text())
    test_days = report["config"]["test_days"]
    test = sessions[(sessions.day >= test_days[0]) & (sessions.day <= test_days[1])]
    test = test.sample(min(n_eval, len(test)), random_state=seed).sort_values("session_id")

    b = load_bundle(art)
    eng = b.engine
    lsa = lsa_retriever(b)
    qu_v0 = QueryUnderstanding(b.products, world.categories, spell=False)
    sales = eng.stats.buys
    pers_cols = [FEATURE_NAMES.index(f) for f in FEATURE_GROUPS["personalization"]]

    per = {name: {"ndcg": [], "mrr": [], "oos10": [], "recall": []} for name, _ in SYSTEMS}
    forms = []
    stock_cache = {}
    chan_cache = {}
    for i, r in enumerate(test.itertuples(index=False)):
        key = (r.day, r.store_id)
        if key not in stock_cache:
            stock_cache[key] = world.in_stock(*key)
        stock = stock_cache[key]
        gain = world.session_gain(intent_of(r._asdict()), r.user_id, stock)
        forms.append(r.i_form)

        def record(name, ranked, cand_ids):
            ranked = np.asarray(ranked, dtype=np.int64)
            per[name]["ndcg"].append(ndcg_at_k(ranked, gain, 10))
            per[name]["mrr"].append(mrr_at_k(ranked, gain, 10))
            per[name]["oos10"].append(float((~stock[ranked[:10]]).mean()) if len(ranked) else np.nan)
            per[name]["recall"].append(recall(np.asarray(cand_ids, dtype=np.int64), gain))

        # v0 production
        ids, s = eng.retriever.bm25.search(qu_v0.parse(r.query).tokens, 50)
        if len(ids):
            sc = s / s.max() + 0.3 * np.log1p(sales[ids]) / np.log1p(sales.max() + 1)
            ids = ids[np.argsort(-sc, kind="stable")]
        record("v0_production", ids, ids)
        # shared parse / channels for the new stack
        if r.query not in chan_cache:
            pq = eng.qu.parse(r.query)
            chan_cache[r.query] = (pq, eng.retriever.channels(pq), lsa.channels(pq))
        pq, ch, ch_lsa = chan_cache[r.query]
        bm_full, lex_ids, d_ids, cat_ids, qv = ch
        record("bm25_qu", lex_ids, lex_ids)
        record("dense_two_tower", d_ids, d_ids)
        record("dense_lsa", ch_lsa[2], ch_lsa[2])
        cand = eng.retriever.retrieve(pq, channels=ch)
        record("hybrid_rrf", cand.ids, cand.ids)
        record("v1_hybrid_instock", cand.ids[stock[cand.ids]], cand.ids)
        for name, model_key, zero in [("ltr_clicks_naive", "ltr_clicks_naive", []),
                                      ("ltr_ipw_no_personalization", "ltr_clicks_ipw_no_personalization", pers_cols),
                                      ("ltr_oracle_labels", "ltr_oracle_labels", []),
                                      ("quickrank", "ltr_clicks_ipw", [])]:
            eng.model, eng.zero_features = b.models[model_key], zero
            res = eng.search(r.query, r.user_id, stock, k=200, mode="ltr", oos_policy="filter", candidates=cand)
            record(name, res.ids, cand.ids)
        eng.model, eng.zero_features = b.models["ltr_clicks_ipw"], []
        if (i + 1) % 1000 == 0:
            log.info("  evaluated %d/%d sessions", i + 1, len(test))

    forms = np.array(forms)
    out: dict = {"n_sessions": int(len(test)), "test_days": test_days, "systems": {}, "by_query_form": {},
                 "significance": {}, "eval_seconds": None}
    arr = {n: {m: np.array(v, dtype=float) for m, v in d.items()} for n, d in per.items()}
    for name, desc in SYSTEMS:
        row = {"description": desc}
        for m in ("ndcg", "mrr", "oos10", "recall"):
            mean, lo, hi = bootstrap_ci(arr[name][m], n_boot=1000)
            row[m] = {"mean": mean, "ci95": [lo, hi]}
        out["systems"][name] = row
    for f in sorted(set(forms)):
        m = forms == f
        out["by_query_form"][f] = {"n": int(m.sum()), **{name: float(np.nanmean(arr[name]["ndcg"][m]))
                                                         for name in ("v0_production", "v1_hybrid_instock", "quickrank")}}
    pairs = [("v0_production", "quickrank"), ("v1_hybrid_instock", "quickrank"), ("ltr_clicks_naive", "quickrank"),
             ("ltr_ipw_no_personalization", "quickrank"), ("dense_lsa", "dense_two_tower"),
             ("bm25_qu", "hybrid_rrf"), ("quickrank", "ltr_oracle_labels")]
    for a, bb in pairs:
        out["significance"][f"{bb} vs {a}"] = paired_bootstrap(arr[a]["ndcg"], arr[bb]["ndcg"])
    out["eval_seconds"] = time.time() - t0
    (art / "eval_report.json").write_text(json.dumps(out, indent=2))
    np.savez_compressed(art / "sim" / "eval_per_session.npz",
                        forms=forms, **{f"{n}__{m}": v for n, d in arr.items() for m, v in d.items()})
    return out


def to_markdown(rep: dict) -> str:
    lines = ["| System | NDCG@10 (95% CI) | MRR@10 | Out-of-stock in top 10 | Candidate recall |",
             "|---|---|---|---|---|"]
    for name, row in rep["systems"].items():
        n = row["ndcg"]
        lines.append(f"| `{name}` | {n['mean']:.4f} ({n['ci95'][0]:.4f}-{n['ci95'][1]:.4f}) | "
                     f"{row['mrr']['mean']:.4f} | {100 * row['oos10']['mean']:.1f}% | {row['recall']['mean']:.3f} |")
    lines += ["", "| Comparison (NDCG@10) | Delta | 95% CI | p |", "|---|---|---|---|"]
    for k, v in rep["significance"].items():
        lines.append(f"| {k} | {v['delta']:+.4f} | {v['ci_low']:+.4f} to {v['ci_high']:+.4f} | {v['p_value']:.4f} |")
    lines += ["", "| Query form | n | v0_production | v1_hybrid_instock | quickrank |", "|---|---|---|---|---|"]
    for f, v in rep["by_query_form"].items():
        lines.append(f"| {f} | {v['n']} | {v['v0_production']:.3f} | {v['v1_hybrid_instock']:.3f} | {v['quickrank']:.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--n", type=int, default=5000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    rep = run(Path(a.art), a.n)
    md = to_markdown(rep)
    (Path(a.art) / "eval_report.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
