"""Compare two quick-commerce artifact sets on identical test traffic (e.g. artifacts-v2 vs a v3 candidate).

    python scripts/compare_models.py --old OLD/quickcommerce --new NEW/quickcommerce --out docs/MODEL_COMPARISON.md

Both directories need sim/hidden_truth.joblib (the simulator's truth for their own world) and must have been
evaluated with `python -m quickrank.evaluate --art DIR` (same test days, 5,000 sessions, seed 0).

Reports: data quality of both catalogues; every system's NDCG@10/MRR/recall/OOS with paired bootstrap
deltas on the same sessions; a price-feature ablation (the shipped ranker retrained without log_price and
price_z_in_type); the old rankers run on the new catalogue (what happens if you fix data but don't retrain);
substitute quality against the simulator's truth and their price closeness; search latency.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quickrank.artifacts import load_bundle  # noqa: E402
from quickrank.data.catalog_checks import validate_catalog  # noqa: E402
from quickrank.data.simulator import intent_of  # noqa: E402
from quickrank.pipeline import CFG  # noqa: E402
from quickrank.ranking.features import FEATURE_NAMES  # noqa: E402
from quickrank.ranking.lambdamart import LambdaMART  # noqa: E402
from quickrank.ranking.metrics import paired_bootstrap  # noqa: E402

PRICE_FEATURES = ["log_price", "price_z_in_type"]


def evaluate(art: Path) -> tuple[dict, dict]:
    subprocess.run([sys.executable, "-m", "quickrank.evaluate", "--art", str(art)], check=True, cwd=ROOT,
                   stdout=subprocess.DEVNULL)
    rep = json.loads((art / "eval_report.json").read_text())
    per = np.load(art / "sim" / "eval_per_session.npz")
    return rep, {k: per[k] for k in per.files}


def with_models(src: Path, models: dict[str, str], tmp: Path, name: str) -> Path:
    """A copy of an artifact dir with some ranker JSON files replaced (the registry hash is updated too)."""
    dst = tmp / name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("eval_per_session.npz", "ltr_click_data.npz"))
    import hashlib
    conn = sqlite3.connect(dst / "quickrank.db")
    for model, text in models.items():
        p = dst / "models" / f"{model}.json"
        p.write_text(text)
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        conn.execute("UPDATE model_registry SET artifact_sha=? WHERE model_id=?", (sha, model))
    conn.commit()
    conn.close()
    return dst


def train_without_price(art: Path) -> tuple[str, dict]:
    d = np.load(art / "sim" / "ltr_click_data.npz")
    cols = [FEATURE_NAMES.index(f) for f in PRICE_FEATURES]
    Xtr, Xva = d["Xtr"].copy(), d["Xva"].copy()
    Xtr[:, cols] = 0.0                      # constant: the trees can never split on price
    Xva[:, cols] = 0.0
    t0 = time.time()
    m = LambdaMART(**CFG["ltr"]).fit(Xtr, d["ytr"], d["otr"], weights=d["wtr"], X_val=Xva, y_val=d["yva"],
                                     val_offsets=d["ova"], val_weights=d["wva"])
    return m.forest.to_json(), {"trees": len(m.trees), "train_seconds": round(time.time() - t0, 1)}


def substitute_quality(art: Path, n: int = 3000) -> dict:
    """For test sessions whose best true match is out of stock: mean true gain of QuickRank's 3 substitutes,
    and how far their unit price is from the wanted item's (|log ratio|; 0 = same price per unit)."""
    hidden = joblib.load(art / "sim" / "hidden_truth.joblib")
    world, sessions = hidden["world"], hidden["sessions"]
    rep = json.loads((art / "pipeline_report.json").read_text())
    lo, hi = rep["config"]["test_days"]
    test = sessions[(sessions.day >= lo) & (sessions.day <= hi)].sample(frac=1.0, random_state=1)
    eng = load_bundle(art).engine
    unit = world.products.price.values / world.products.size_base.values
    gains, dist, cases, stock_cache = [], [], 0, {}
    allin = np.ones(len(world.products), bool)
    for r in test.itertuples(index=False):
        key = (r.day, r.store_id)
        if key not in stock_cache:
            stock_cache[key] = world.in_stock(*key)
        stock = stock_cache[key]
        intent = intent_of(r._asdict())
        want = int(np.argmax(world.session_gain(intent, r.user_id, allin)))
        if stock[want] or world.session_gain(intent, r.user_id, allin)[want] < 2:
            continue
        subs = eng.substitutes(want, stock, 3)
        if not len(subs):
            continue
        g = world.session_gain(intent, r.user_id, stock)
        gains.append(float(np.mean(g[subs])))
        same_unit = world.products.size_unit.values[subs] == world.products.size_unit.values[want]
        dist += list(np.abs(np.log(unit[subs][same_unit] / unit[want])))
        cases += 1
        if cases >= n:
            break
    return {"cases": cases, "mean_true_gain_top3": round(float(np.mean(gains)), 4),
            "median_abs_log_unit_price_ratio": round(float(np.median(dist)), 4),
            "share_within_25pct_unit_price": round(float(np.mean(np.array(dist) <= np.log(1.25))), 4)}


def latency(art: Path, n: int = 500) -> dict:
    hidden = joblib.load(art / "sim" / "hidden_truth.joblib")
    sessions = hidden["sessions"]
    q = sessions.sample(n, random_state=2)
    b = load_bundle(art)
    eng, world = b.engine, hidden["world"]
    stock = world.in_stock(24, 0)
    for qt in q["query"].head(20):                          # warm-up
        eng.search(qt, None, stock, 20)
    ms = []
    for r in q.itertuples(index=False):
        t0 = time.perf_counter()
        eng.search(r.query, int(r.user_id), stock, 20)
        ms.append((time.perf_counter() - t0) * 1e3)
    ms.sort()
    return {"queries": n, "p50_ms": round(ms[n // 2], 2), "p95_ms": round(ms[int(n * .95)], 2),
            "p99_ms": round(ms[int(n * .99)], 2)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old-name", default="artifacts-v2")
    ap.add_argument("--new-name", default="v3 candidate")
    ap.add_argument("--out")
    a = ap.parse_args()
    old, new = Path(a.old), Path(a.new)
    out: dict = {"old": a.old_name, "new": a.new_name}

    po, pn = load_bundle(old).products, load_bundle(new).products
    def dq(p):
        iss = validate_catalog(p)
        return {"products": int(len(p)), "with_errors": len({i["product_id"] for i in iss if i["severity"] == "error"}),
                "warnings": len({i["product_id"] for i in iss if i["severity"] == "warn"}),
                "price_min": float(p.price.min()), "price_max": float(p.price.max())}
    out["data_quality"] = {"old": dq(po), "new": dq(pn),
                           "prices_changed": int((po.price.values != pn.price.values).sum()),
                           "titles_changed": int((po.title.values != pn.title.values).sum())}

    rep_o, per_o = evaluate(old)
    rep_n, per_n = evaluate(new)
    same = all(np.array_equal(per_o[f"{s}__ndcg"], per_n[f"{s}__ndcg"]) for s in ("bm25_qu", "v0_production"))
    out["same_test_sessions"] = bool(same)
    rows = {}
    for s in rep_o["systems"]:
        o, n = rep_o["systems"][s], rep_n["systems"][s]
        rows[s] = {m: {"old": round(o[m]["mean"], 4), "new": round(n[m]["mean"], 4)} for m in ("ndcg", "mrr", "recall", "oos10")}
        rows[s]["ndcg_delta"] = paired_bootstrap(per_o[f"{s}__ndcg"], per_n[f"{s}__ndcg"])
    out["systems"] = rows

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        text, info = train_without_price(new)
        abl = with_models(new, {"ltr_clicks_ipw": text}, tmp, "no_price")
        rep_a, per_a = evaluate(abl)
        out["price_ablation"] = {**info, "quickrank_ndcg_without_price": round(rep_a["systems"]["quickrank"]["ndcg"]["mean"], 4),
                                 "quickrank_ndcg_with_price": round(rep_n["systems"]["quickrank"]["ndcg"]["mean"], 4),
                                 "delta_from_price": paired_bootstrap(per_a["quickrank__ndcg"], per_n["quickrank__ndcg"])}
        imp = json.loads((new / "pipeline_report.json").read_text())["models"]["ltr_clicks_ipw"]["feature_importance_gain"]
        imp_o = json.loads((old / "pipeline_report.json").read_text())["models"]["ltr_clicks_ipw"]["feature_importance_gain"]
        out["price_feature_gain_share"] = {"old": {f: g for f, g in imp_o if f in PRICE_FEATURES},
                                           "new": {f: g for f, g in imp if f in PRICE_FEATURES},
                                           "note": "share of total split gain, top-15 features only"}
        models = {m: (old / "models" / f"{m}.json").read_text() for m in
                  ("ltr_clicks_naive", "ltr_clicks_ipw", "ltr_clicks_ipw_no_personalization")}
        stale = with_models(new, models, tmp, "old_models_new_data")
        rep_s, per_s = evaluate(stale)
        out["old_models_on_new_catalogue"] = {
            "quickrank_ndcg": round(rep_s["systems"]["quickrank"]["ndcg"]["mean"], 4),
            "vs_retrained": paired_bootstrap(per_s["quickrank__ndcg"], per_n["quickrank__ndcg"])}

    out["substitutes"] = {"old": substitute_quality(old), "new": substitute_quality(new)}
    out["latency"] = {"old": latency(old), "new": latency(new)}
    print(json.dumps(out, indent=1))
    if a.out:
        Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
