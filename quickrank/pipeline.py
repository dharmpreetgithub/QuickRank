"""End-to-end offline pipeline: simulate -> log -> learn -> train rankers -> persist artifacts.

Temporal protocol (no peeking into the future):

  days  0-9   production v0 (BM25 + sales) serves traffic; its logs train the
              query classifier and the two-tower encoder
  days 10-23  v1 "retrieval launch" (query understanding + hybrid RRF + stock
              filter) serves traffic; its logs train the LambdaMART ranker
              (10-21 train, 22-23 validation; features computed point-in-time)
  days 24-29  held-out test window (quickrank/evaluate.py)

Training the ranker on logs of the retrieval stack it will sit on top of keeps
the training and serving candidate distributions aligned.

Every model consumes only logged, observable data (queries, impressions,
clicks, purchases, catalog, inventory). The simulator's hidden truth is used
for two things only: generating the clicks, and scoring the held-out test set.
The one deliberate exception is the "oracle" ranker, trained on true labels
to show the ceiling for this feature set.

Run:  python -m quickrank.pipeline --out artifacts
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from quickrank.data.simulator import MAX_SHOWN, build_world, generate_sessions, intent_of, simulate_clicks
from quickrank.personalization.profiles import BehaviourStats
from quickrank.ranking.features import FEATURE_GROUPS, FEATURE_NAMES, ProductTable, build_features, register_types
from quickrank.ranking.lambdamart import LambdaMART
from quickrank.ranking.propensity import estimate_propensity
from quickrank.ranking.query_classifier import QueryTypeClassifier
from quickrank.retrieval.bm25 import BM25F
from quickrank.retrieval.dense import DenseEncoder, IVFIndex, product_text
from quickrank.retrieval.hybrid import HybridRetriever
from quickrank.storage import db
from quickrank.text.query_understanding import QueryUnderstanding

log = logging.getLogger("quickrank.pipeline")
P_CLIP = 0.1

CFG = dict(seed=7, n_days=30, sessions_per_day=2800, random_frac=0.05,
           repr_days=(0, 9), train_days=(10, 21), val_days=(22, 23), test_days=(24, 29),
           dense_dim=96, ivf_nlist=48, oracle_lists=6000,
           ltr=dict(n_trees=300, learning_rate=0.1, max_depth=6, min_samples_leaf=60, subsample=0.6,
                    early_stopping=40))


# ---------------------------------------------------------------- helpers
class StockCache:
    def __init__(self, world):
        self.world, self.c = world, {}

    def __call__(self, day, store):
        key = (int(day), int(store))
        if key not in self.c:
            self.c[key] = self.world.in_stock(*key)
        return self.c[key]


def make_stats(world, products: pd.DataFrame) -> BehaviourStats:
    return BehaviourStats(len(world.users), len(products), len(world.brands), len(world.categories),
                          len(world.types), products.brand_id.values, products.cat_id.values,
                          products.type_id.values, ~products.veg.values.astype(bool))


def replay(world, sessions: pd.DataFrame, rank_fn, stock: StockCache, seed: int) -> pd.DataFrame:
    """Serve each session with `rank_fn(row, sales) -> product ids`, render the top MAX_SHOWN and
    simulate clicks / purchases. A randomised slice gets its top-10 shuffled (for propensity estimation)."""
    rng = np.random.default_rng(seed)
    sales = np.zeros(len(world.products))
    out = []
    for _day, day_sess in sessions.groupby("day", sort=True):
        day_buys = np.zeros_like(sales)
        for r in day_sess.itertuples(index=False):
            shown = np.asarray(rank_fn(r, sales), dtype=np.int64)[:MAX_SHOWN]
            if len(shown) == 0:
                continue
            if r.randomized:
                head = shown[:10].copy()
                rng.shuffle(head)
                shown = np.concatenate([head, shown[10:]])
            gain = world.session_gain(intent_of(r._asdict()), r.user_id, stock(r.day, r.store_id))
            click, buy = simulate_clicks(gain[shown], rng)
            np.add.at(day_buys, shown[buy], 1)
            for k, pid in enumerate(shown):
                out.append((r.session_id, k + 1, int(pid), int(click[k]), int(buy[k])))
        sales += day_buys
    return pd.DataFrame(out, columns=["session_id", "rank", "product_id", "clicked", "purchased"])


def v0_policy(qu_v0: QueryUnderstanding, bm25: BM25F):
    """Production v0: lexicon-only parsing, BM25F top-50 blended with running sales, stock-blind."""
    cache: dict = {}

    def rank(r, sales):
        if r.query not in cache:
            cache[r.query] = bm25.search(qu_v0.parse(r.query).tokens, 50)
        ids, s = cache[r.query]
        if len(ids) == 0:
            return ids
        score = s / s.max() + 0.3 * np.log1p(sales[ids]) / np.log1p(sales.max() + 1)
        return ids[np.argsort(-score, kind="stable")]
    return rank


def v1_policy(chan, retriever, stock: StockCache):
    """Production v1 (retrieval launch): full query understanding + hybrid RRF, out-of-stock filtered."""
    def rank(r, _sales):
        pq, ch = chan(r.query)
        cand = retriever.retrieve(pq, channels=ch)
        return cand.ids[stock(r.day, r.store_id)[cand.ids]]
    return rank


class ChannelCache:
    """Retrieval channels depend only on the query string; cache them across sessions."""

    def __init__(self, qu: QueryUnderstanding, retriever: HybridRetriever):
        self.qu, self.r, self.c = qu, retriever, {}

    def __call__(self, q: str):
        if q not in self.c:
            pq = self.qu.parse(q)
            self.c[q] = (pq, self.r.channels(pq))
        return self.c[q]


def feature_replay(world, sessions, impressions, chan: ChannelCache, retriever, pt, qclf, stock, prop,
                   feature_days: tuple[int, int], log_every=5000):
    """Walk the logs in time order. For sessions inside `feature_days`, build features with the
    behaviour statistics *as they were at the start of that day*; then fold the day's events in."""
    stats = make_stats(world, world.products)
    imp_by_sess = {sid: g for sid, g in impressions.groupby("session_id", sort=False)}
    rows = {"X": [], "y": [], "w": [], "len": [], "sid": [], "rank": []}
    n = 0
    for day, day_sess in sessions.groupby("day", sort=True):
        if feature_days[0] <= day <= feature_days[1]:
            for r in day_sess.itertuples(index=False):
                g = imp_by_sess.get(r.session_id)
                if g is None or g.clicked.sum() == 0:
                    continue
                pq, ch = chan(r.query)
                ids = g.product_id.values
                cand = retriever.retrieve(pq, restrict_to=ids, channels=ch)
                X = build_features(pq, cand, pt, stats, stock(r.day, r.store_id), r.user_id, qclf)
                y = g.clicked.values + g.purchased.values           # 0 skip, 1 click, 2 purchase
                # clipped inverse propensity: caps the weight at 1/P_CLIP to bound variance
                w = np.where(g.clicked.values > 0, 1.0 / np.maximum(prop.p(g["rank"].values), P_CLIP), 1.0)
                rows["X"].append(X); rows["y"].append(y); rows["w"].append(w)
                rows["len"].append(len(ids)); rows["sid"].append(r.session_id); rows["rank"].append(g["rank"].values)
                n += 1
                if n % log_every == 0:
                    log.info("  feature replay: %d sessions", n)
        day_imp = impressions[impressions.session_id.isin(day_sess.session_id)]
        if len(day_imp):
            users = day_imp.session_id.map(day_sess.set_index("session_id").user_id).values
            stats.update(users, day_imp.product_id.values, prop.p(day_imp["rank"].values),
                         day_imp.clicked.values, day_imp.purchased.values)
    offsets = np.concatenate([[0], np.cumsum(rows["len"])])
    return (np.vstack(rows["X"]), np.concatenate(rows["y"]).astype(float), np.concatenate(rows["w"]), offsets,
            np.array(rows["sid"]), stats)


def split_by_session(X, y, w, offsets, sids, sessions, day_range):
    days = sessions.set_index("session_id").loc[sids].day.values
    keep = np.flatnonzero((days >= day_range[0]) & (days <= day_range[1]))
    lens = np.diff(offsets)[keep]
    idx = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in keep])
    return X[idx], y[idx], w[idx], np.concatenate([[0], np.cumsum(lens)])


def oracle_dataset(world, sessions, chan, retriever, pt, qclf, stats, stock, k=50):
    """Ground-truth-labelled training lists over the *served* candidate distribution (upper bound only)."""
    Xs, ys, lens = [], [], []
    for r in sessions.itertuples(index=False):
        pq, ch = chan(r.query)
        st = stock(r.day, r.store_id)
        cand = retriever.retrieve(pq, channels=ch)
        cand = cand.take(np.flatnonzero(st[cand.ids])[:k])     # same head the ranker sees when serving
        if len(cand.ids) < 2:
            continue
        gain = world.session_gain(intent_of(r._asdict()), r.user_id, st)[cand.ids]
        if gain.max() == 0:
            continue
        Xs.append(build_features(pq, cand, pt, stats, st, r.user_id, qclf))
        ys.append(gain.astype(float)); lens.append(len(cand.ids))
    return np.vstack(Xs), np.concatenate(ys), np.concatenate([[0], np.cumsum(lens)])


def sha_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- main
def run(out: Path, quick: bool = False) -> dict:
    t_start = time.time()
    cfg = dict(CFG)
    if quick:
        cfg.update(sessions_per_day=600, oracle_lists=1500,
                   ltr=dict(n_trees=60, learning_rate=0.1, max_depth=5, min_samples_leaf=40))
    out.mkdir(parents=True, exist_ok=True)
    (out / "sim").mkdir(exist_ok=True)
    report: dict = {"config": cfg}

    # 1. simulate world + sessions -------------------------------------------------
    log.info("[1/9] simulating world and search sessions")
    world = build_world(cfg["seed"])
    sessions = generate_sessions(world, cfg["n_days"], cfg["sessions_per_day"], cfg["random_frac"], seed=cfg["seed"] + 4)
    joblib.dump({"world": world, "sessions": sessions}, out / "sim" / "hidden_truth.joblib", compress=3)
    report["world"] = {"products": len(world.products), "stores": len(world.stores), "users": len(world.users),
                       "sessions": len(sessions), "product_types": len(world.types), "brands": len(world.brands)}
    log.info("  %s", report["world"])

    # 2. relational store ------------------------------------------------------------
    log.info("[2/9] loading catalog, stores, users and inventory into SQLite")
    db_path = out / "quickrank.db"
    if db_path.exists():
        db_path.unlink()
    conn = db.connect(db_path)
    db.migrate(conn)
    db.load_world(conn, world, stock_day=cfg["test_days"][1])
    products = db.read_products(conn)          # observable columns only
    register_types(world.types)

    # 3. lexical index + v0 logging policy ------------------------------------------
    d_v0 = (0, cfg["repr_days"][1])
    log.info("[3/9] serving days %s-%s with production v0 (BM25 + sales) to collect click logs", *d_v0)
    bm25 = BM25F(products)
    qu_v0 = QueryUnderstanding(products, world.categories, spell=False)
    qu = QueryUnderstanding(products, world.categories, spell=True)
    stock = StockCache(world)
    s_v0 = sessions[sessions.day <= d_v0[1]]
    i_v0 = replay(world, s_v0, v0_policy(qu_v0, bm25), stock, seed=cfg["seed"] + 5)
    db.write_logs(conn, s_v0, i_v0, "v0_bm25_sales")

    # 4. representation learning on v0 logs -----------------------------------------
    log.info("[4/9] learning query classifier and two-tower encoder from v0 logs")
    rep_i = i_v0[i_v0.clicked == 1].merge(s_v0[["session_id", "query"]], on="session_id")
    rewritten = {q: (qu.parse(q).rewritten or qu.parse(q).normalized) for q in rep_i["query"].unique()}
    rep_i["qtext"] = rep_i["query"].map(rewritten)
    qclf = QueryTypeClassifier(len(world.types)).fit(rep_i.qtext.tolist(),
                                                     products.type_id.values[rep_i.product_id].tolist())
    texts = product_text(products)
    enc_lsa = DenseEncoder(cfg["dense_dim"]).fit_lsa(texts + rep_i.qtext.unique().tolist())
    enc = DenseEncoder(cfg["dense_dim"]).fit_lsa(texts + rep_i.qtext.unique().tolist())
    prod_X = enc.vec.transform(texts)
    hist = enc.fine_tune(rep_i.qtext.tolist(), prod_X, rep_i.product_id.values, epochs=4 if not quick else 1,
                         log=lambda m: log.info(m))
    report["two_tower"] = {"pairs": int(len(rep_i)), "loss_by_epoch": hist}
    prod_vecs = enc.encode_sparse(prod_X)
    ivf = IVFIndex(cfg["ivf_nlist"]).build(prod_vecs)
    pop = np.bincount(i_v0.product_id, weights=i_v0.purchased, minlength=len(products))  # observable sales
    retriever = HybridRetriever(bm25, enc, ivf, prod_vecs, products.cat_id.values, pop)
    pt = ProductTable(products, len(world.types), len(world.categories))
    chan = ChannelCache(qu, retriever)

    # 5. v1 launch: hybrid retrieval serves traffic, logs feed the ranker -----------
    d_v1 = (cfg["train_days"][0], cfg["val_days"][1])
    log.info("[5/9] serving days %s-%s with v1 (query understanding + hybrid RRF + stock filter)", *d_v1)
    s_v1 = sessions[(sessions.day >= d_v1[0]) & (sessions.day <= d_v1[1])]
    i_v1 = replay(world, s_v1, v1_policy(chan, retriever, stock), stock, seed=cfg["seed"] + 6)
    db.write_logs(conn, s_v1, i_v1, "v1_hybrid_rrf")
    logged = pd.concat([s_v0, s_v1])
    imps = pd.concat([i_v0, i_v1], ignore_index=True)

    def log_summary(s_, i_):
        return {"sessions": int(len(s_)), "impressions": int(len(i_)), "ctr": float(i_.clicked.mean()),
                "sessions_with_click": float(i_.groupby("session_id").clicked.max().mean()),
                "purchases_per_session": float(i_.purchased.sum() / len(s_)),
                "zero_result_rate": float(1 - s_.session_id.isin(i_.session_id).mean())}
    report["logs"] = {"v0": log_summary(s_v0, i_v0), "v1": log_summary(s_v1, i_v1)}
    log.info("  %s", report["logs"])

    # 6. propensity estimation from randomised traffic --------------------------------
    log.info("[6/9] estimating position bias from the randomised traffic slice")
    rand_ids = logged[(logged.randomized) & (logged.day <= cfg["train_days"][1])].session_id
    ri = imps[imps.session_id.isin(rand_ids)]
    prop = estimate_propensity(ri["rank"].values, ri.clicked.values, len(rand_ids))
    report["propensity"] = {"eta_hat": prop.eta, "eta_true": 1.0, "n_randomised_sessions": int(len(rand_ids)),
                            "relative_ctr_by_position": prop.raw.round(4).tolist()}
    log.info("  estimated eta=%.3f (simulator truth 1.0) from %d sessions", prop.eta, len(rand_ids))

    # 7. point-in-time feature replay ------------------------------------------------
    log.info("[7/9] point-in-time feature replay over days %s-%s", *d_v1)
    X, y, w, off, sids, stats = feature_replay(world, logged, imps, chan, retriever, pt, qclf, stock, prop, d_v1)
    Xtr, ytr, wtr, otr = split_by_session(X, y, w, off, sids, logged, cfg["train_days"])
    Xva, yva, wva, ova = split_by_session(X, y, w, off, sids, logged, cfg["val_days"])
    np.savez_compressed(out / "sim" / "ltr_click_data.npz", Xtr=Xtr, ytr=ytr, wtr=wtr, otr=otr,
                        Xva=Xva, yva=yva, wva=wva, ova=ova)
    report["ltr_data"] = {"train_lists": int(len(otr) - 1), "train_rows": int(len(ytr)),
                          "val_lists": int(len(ova) - 1), "features": len(FEATURE_NAMES)}
    log.info("  %s", report["ltr_data"])

    # 7. rankers --------------------------------------------------------------------
    log.info("[8/9] training LambdaMART variants")
    models = {}
    pers_cols = [FEATURE_NAMES.index(f) for f in FEATURE_GROUPS["personalization"]]

    def mask_pers(M):
        M = M.copy()
        M[:, pers_cols] = 0.0
        return M

    # the naive variant is validated the naive way too (raw clicks); IPW variants on IPS-weighted pairs
    variants = {
        "ltr_clicks_naive": (Xtr, None, Xva, None),
        "ltr_clicks_ipw": (Xtr, wtr, Xva, wva),
        "ltr_clicks_ipw_no_personalization": (mask_pers(Xtr), wtr, mask_pers(Xva), wva),
    }
    timings = {}
    for name, (Xa, wa, Xv, wv) in variants.items():
        t0 = time.time()
        log.info("  %s", name)
        m = LambdaMART(**cfg["ltr"]).fit(Xa, ytr, otr, weights=wa, X_val=Xv, y_val=yva, val_offsets=ova,
                                         val_weights=wv, log=lambda s: log.info(s))
        models[name] = m
        timings[name] = time.time() - t0
    # oracle: same features, true graded labels over served candidates (ceiling, not a deployable model)
    log.info("  ltr_oracle_labels (upper bound)")
    tr_sess = logged[(logged.day >= cfg["train_days"][0]) & (logged.day <= cfg["train_days"][1])]
    tr_sess = tr_sess.sample(min(len(tr_sess), cfg["oracle_lists"]), random_state=0)
    va_sess = logged[(logged.day >= cfg["val_days"][0])].sample(frac=1.0, random_state=0).head(2000)
    Xo, yo, oo = oracle_dataset(world, tr_sess, chan, retriever, pt, qclf, stats, stock, k=60)
    Xov, yov, oov = oracle_dataset(world, va_sess, chan, retriever, pt, qclf, stats, stock, k=60)
    t0 = time.time()
    models["ltr_oracle_labels"] = LambdaMART(**cfg["ltr"]).fit(Xo, yo, oo, X_val=Xov, y_val=yov, val_offsets=oov,
                                                                log=lambda s: log.info(s))
    timings["ltr_oracle_labels"] = time.time() - t0
    report["training_seconds"] = timings

    # 8. persist ---------------------------------------------------------------------
    log.info("[9/9] persisting artifacts and registering models")
    (out / "models").mkdir(exist_ok=True)
    reg = []
    for name, m in models.items():
        p = out / "models" / f"{name}.json"
        p.write_text(m.forest.to_json())
        gain = m.feature_gain / max(m.feature_gain.sum(), 1e-12)
        imp = sorted(zip(FEATURE_NAMES, gain.round(4).tolist()), key=lambda t: -t[1])
        meta = {"trees": len(m.trees),
                "best_val_pair_loss": min((h.get("val_pair_loss", np.inf) for h in m.history), default=None),
                "feature_importance_gain": imp[:15]}
        report.setdefault("models", {})[name] = meta
        reg.append((name, "lambdamart", db.now(), sha_of(p), json.dumps(meta), int(name == "ltr_clicks_ipw")))
    conn.execute("BEGIN")
    conn.executemany("INSERT OR REPLACE INTO model_registry VALUES (?,?,?,?,?,?)", reg)
    conn.execute("COMMIT")
    joblib.dump({"encoder": enc, "encoder_lsa": enc_lsa, "qclf": qclf, "prod_vecs": prod_vecs, "ivf": ivf,
                 "popularity": pop, "propensity_eta": prop.eta, "types": world.types,
                 "categories": world.categories}, out / "models" / "retrieval.joblib", compress=3)
    np.savez_compressed(out / "models" / "behaviour_stats.npz",
                        **{k: v for k, v in stats.__dict__.items() if isinstance(v, np.ndarray)})
    report["pipeline_seconds"] = time.time() - t_start
    (out / "pipeline_report.json").write_text(json.dumps(report, indent=2, default=float))
    log.info("done in %.0fs", report["pipeline_seconds"])
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--quick", action="store_true", help="small run for CI / smoke tests")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(Path(a.out), quick=a.quick)


if __name__ == "__main__":
    main()
