"""ESCI Task 1 (query-product re-ranking) on real human labels: features, models, baselines, ablations.

Protocol
  * Official US small-version split. 10% of *train* queries (hash of query id) are
    held out as validation for early stopping and model selection. The official
    test split is scored once, at the end.
  * Corpus statistics (BM25 idf, TF-IDF vocabulary) are fitted on product text
    only. That uses no labels, the same as a production index built over the catalog.
  * The two-tower encoder trains on train-subset labels only.

Metrics: the official KDD Cup 2022 Task 1 metric (NDCG over the full candidate list
with gains E=1, S=0.1, C=0.01, I=0) plus NDCG@10, MRR@10, P@5 and Recall@10 for
Exact matches, each with a 95% bootstrap CI over queries and paired tests.

Run:  python -m quickrank.esci.ranking --data data/esci --out artifacts/esci
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from quickrank.esci.data import OFFICIAL_GAIN
from quickrank.models.two_tower import TwoTowerEncoder
from quickrank.ranking.lambdamart import LambdaMART
from quickrank.ranking.metrics import bootstrap_ci, paired_bootstrap
from quickrank.retrieval.sparse_bm25 import BM25Index

log = logging.getLogger("quickrank.esci.ranking")
WORD = re.compile(r"\w+")
NUM = re.compile(r"\d+(?:\.\d+)?")

N_FOLDS = 3
FIELDS = {"title": "product_title", "brand": "product_brand", "color": "product_color",
          "bullets": "product_bullet_point", "desc": "product_description"}


def product_text(df: pd.DataFrame) -> list[str]:
    return (df.product_title + " " + df.product_brand + " " + df.product_color).tolist()


# --------------------------------------------------------------------------- metrics
def list_metrics(grades: np.ndarray, scores: np.ndarray) -> dict:
    """Metrics for one query's candidate list."""
    order = np.argsort(-scores, kind="stable")
    g = grades[order]
    gain = OFFICIAL_GAIN[g]
    disc = 1.0 / np.log2(np.arange(2, len(g) + 2))
    ideal = np.sort(OFFICIAL_GAIN[grades])[::-1]
    idcg_full, idcg10 = (ideal * disc).sum(), (ideal[:10] * disc[:10]).sum()
    exact = g == 3
    n_exact = int((grades == 3).sum())
    first = np.flatnonzero(exact[:10])
    return {
        "ndcg": (gain * disc).sum() / idcg_full if idcg_full > 0 else np.nan,
        "ndcg@10": (gain[:10] * disc[:10]).sum() / idcg10 if idcg10 > 0 else np.nan,
        "mrr@10": (1.0 / (first[0] + 1) if len(first) else 0.0) if n_exact else np.nan,
        "p@5": exact[:5].mean() if n_exact else np.nan,
        "recall@10": exact[:10].sum() / n_exact if n_exact else np.nan,
    }


def evaluate(df: pd.DataFrame, scores: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, list] = {}
    for _, idx in df.groupby("query_id", sort=False).indices.items():
        m = list_metrics(df.grade.values[idx], scores[idx])
        for k, v in m.items():
            out.setdefault(k, []).append(v)
    return {k: np.array(v, dtype=float) for k, v in out.items()}


# --------------------------------------------------------------------------- features
class FeatureBuilder:
    """Pairwise features from per-field BM25 indexes, the two-tower encoder and cheap string checks.

    Memory: everything per product is a sparse matrix or a NumPy array. An earlier version kept
    Python token sets and a char-TF-IDF vocabulary for 480k products and ran out of memory at 6 GB."""

    def __init__(self, products: pd.DataFrame, encoder: TwoTowerEncoder):
        t0 = time.time()
        self.row = {p: i for i, p in enumerate(products.product_id.values)}
        all_text = (products.product_title + " " + products.product_brand + " " + products.product_color + " " +
                    products.product_bullet_point)
        self.bm25 = {f: BM25Index().fit(products[c].tolist()) for f, c in FIELDS.items()}
        self.bm25["all"] = BM25Index().fit(all_text.tolist())
        del all_text
        self.encoder = encoder
        self.pvec = encoder.encode(product_text(products), "product")
        self.titles = products.product_title.str.lower().values
        self.brands = products.product_brand.str.lower().values
        self.len = {f: np.diff(self.bm25[f].W.indptr).astype(np.float32) for f in FIELDS}   # distinct terms per field
        log.info("feature builder ready in %.0fs (%d products)", time.time() - t0, len(products))

    NAMES = ["bm25_title", "bm25_brand", "bm25_color", "bm25_bullets", "bm25_desc", "bm25_all", "q_cov_title",
             "q_cov_all", "phrase_in_title", "brand_in_query", "num_in_query", "num_match", "two_tower_cos",
             "q_len", "title_len", "bullets_len", "desc_len", "has_brand", "list_size",
             "bm25_title_gap", "bm25_title_pct", "bm25_all_gap", "bm25_all_pct", "two_tower_gap", "two_tower_pct"]
    GROUPS = {"lexical": ["bm25_title", "bm25_brand", "bm25_color", "bm25_bullets", "bm25_desc", "bm25_all",
                          "q_cov_title", "q_cov_all", "phrase_in_title", "brand_in_query", "num_match",
                          "bm25_title_gap", "bm25_title_pct", "bm25_all_gap", "bm25_all_pct"],
              "dense": ["two_tower_cos", "two_tower_gap", "two_tower_pct"],
              "list_context": ["bm25_title_gap", "bm25_title_pct", "bm25_all_gap", "bm25_all_pct", "two_tower_gap",
                               "two_tower_pct", "list_size"]}

    def build(self, df: pd.DataFrame, encoder: TwoTowerEncoder | None = None, pvec: np.ndarray | None = None) -> pd.DataFrame:
        """`encoder`/`pvec` override the dense model, for out-of-fold features on training pairs."""
        encoder = encoder or self.encoder
        pvec = self.pvec if pvec is None else pvec
        rows = df.product_id.map(self.row).values
        q = df["query"].tolist()
        F = {f"bm25_{f}": self.bm25[f].score_pairs(q, rows) for f in list(FIELDS) + ["all"]}
        uq = df["query"].unique().tolist()
        uq_ix = {s: i for i, s in enumerate(uq)}
        qi = df["query"].map(uq_ix).values
        q_len = np.array([len(WORD.findall(s.lower())) for s in uq], np.float32)[qi]
        F["q_cov_title"] = self.bm25["title"].coverage_pairs(q, rows, q_len)
        F["q_cov_all"] = self.bm25["all"].coverage_pairs(q, rows, q_len)
        ql = [s.lower() for s in uq]
        qnum = [set(NUM.findall(s)) for s in uq]
        phrase = np.empty(len(df), np.float32)
        bq = np.empty(len(df), np.float32)
        nm = np.empty(len(df), np.float32)
        for j, (a, r) in enumerate(zip(qi, rows)):
            t = self.titles[r]
            phrase[j] = float(ql[a] in t)
            b = self.brands[r]
            bq[j] = float(bool(b) and b in ql[a])
            nm[j] = (len(qnum[a] & set(NUM.findall(t))) / len(qnum[a])) if qnum[a] else 0.0
        F.update(phrase_in_title=phrase, brand_in_query=bq, num_match=nm,
                 num_in_query=np.array([float(bool(qnum[a])) for a in qi], np.float32))
        qv = encoder.encode(uq, "query")
        F["two_tower_cos"] = np.einsum("ij,ij->i", qv[qi], pvec[rows])
        F["q_len"] = q_len
        F["title_len"] = self.len["title"][rows]
        F["bullets_len"] = self.len["bullets"][rows]
        F["desc_len"] = self.len["desc"][rows]
        F["has_brand"] = (self.len["brand"][rows] > 0).astype(np.float32)
        out = pd.DataFrame(F)
        g = df.query_id.values
        out["list_size"] = pd.Series(g).map(pd.Series(g).value_counts()).values.astype(np.float32)
        for src, name in [("bm25_title", "bm25_title"), ("bm25_all", "bm25_all"), ("two_tower_cos", "two_tower")]:
            s = pd.Series(out[src].values)
            grp = s.groupby(g)
            out[f"{name}_gap"] = (s - grp.transform("max")).values
            out[f"{name}_pct"] = grp.rank(pct=True).values
        return out[self.NAMES].astype(np.float32)


# --------------------------------------------------------------------------- models
LGB_PARAMS = dict(objective="lambdarank", metric="ndcg", eval_at=[10], label_gain=list(OFFICIAL_GAIN),
                  learning_rate=0.05, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambdarank_truncation_level=40, verbose=-1, seed=0,
                  num_threads=2)


def group_sizes(df: pd.DataFrame) -> np.ndarray:
    return df.groupby("query_id", sort=False).size().values


def train_lgb(Xtr, ytr, gtr, Xva, yva, gva, cols=None, rounds=3000):
    cols = cols or list(Xtr.columns)
    dtr = lgb.Dataset(Xtr[cols], ytr, group=gtr)
    dva = lgb.Dataset(Xva[cols], yva, group=gva, reference=dtr)
    booster = lgb.train(LGB_PARAMS, dtr, rounds, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    return booster, cols


def run(data: Path, out: Path, epochs: int = 4, quick: bool = False) -> dict:
    t_all = time.time()
    out.mkdir(parents=True, exist_ok=True)
    pair_cols = ["query_id", "query", "product_id", "grade", "subset"]
    df = pd.read_parquet(data / "task1.parquet", columns=pair_cols)
    if quick:   # CI smoke: a few hundred queries per subset
        keep = df.groupby("subset").query_id.unique().apply(lambda a: a[:300]).explode().values
        df = df[df.query_id.isin(keep)].reset_index(drop=True)
    tr, va, te = (df[df.subset == s].reset_index(drop=True) for s in ("train", "val", "test"))
    # product text is loaded once per product, never per (query, product) pair: long descriptions
    # and bullet points duplicated across 600k pairs and their split copies exhausted 7 GB of RAM.
    products = (pd.read_parquet(data / "task1.parquet", columns=["product_id"] + list(FIELDS.values()))
                .drop_duplicates("product_id"))
    products = products[products.product_id.isin(df.product_id)].reset_index(drop=True)
    rep: dict = {"data": {"pairs": {s: int(len(x)) for s, x in [("train", tr), ("val", va), ("test", te)]},
                          "queries": {s: int(x.query_id.nunique()) for s, x in [("train", tr), ("val", va), ("test", te)]},
                          "products": int(len(products))}}

    # ---- two-tower encoder on train labels: positives = Exact, hard negatives = Irrelevant/Complement
    prod_text = dict(zip(products.product_id, product_text(products)))
    va_products = products[products.product_id.isin(va.product_id)]

    def val_fn(e):
        uq = va["query"].unique()
        qv = e.encode(uq.tolist(), "query")
        qmap = {s: i for i, s in enumerate(uq)}
        pv = dict(zip(va_products.product_id, e.encode(product_text(va_products), "product")))
        sc = np.array([qv[qmap[q]] @ pv[p] for q, p in zip(va["query"], va.product_id)])
        return round(float(np.nanmean(evaluate(va, sc)["ndcg"])), 4)

    def train_encoder(pairs: pd.DataFrame, seed: int = 0):
        pos = pairs[pairs.grade == 3]
        negs = pairs[pairs.grade <= 1].groupby("query_id").product_id.apply(list).to_dict()
        rng = np.random.default_rng(seed)
        hard = [prod_text[negs[q][rng.integers(len(negs[q]))]] if q in negs else None for q in pos.query_id]
        enc = TwoTowerEncoder(dim=128, seed=seed, threads=2)
        rep_ = enc.fit(pos["query"].tolist(), [prod_text[p] for p in pos.product_id], hard,
                       epochs=1 if quick else epochs, val_fn=val_fn)
        return enc, rep_, float(np.mean([h is not None for h in hard]))

    # Cross-fitting. A ranker trained on dense scores from an encoder that saw the same training queries
    # learns that those scores are far more reliable than they are on new queries (stacking leakage: an
    # earlier run had dense features *lowering* test NDCG by 0.017 and taking 85% of split gain). So
    # training-pair dense features come from encoders trained on the other folds; val/test pairs, and
    # serving, use the encoder trained on all training queries.
    log.info("training two-tower encoder (all train queries) + %d out-of-fold encoders", N_FOLDS)
    enc, tt, hn_share = train_encoder(tr)
    enc.save(out / "two_tower.pt")
    fold = (pd.util.hash_pandas_object(tr.query_id.astype(np.int64), index=False).values // 7) % N_FOLDS
    oof, enc_folds = [], []
    for f in range(N_FOLDS):
        e_f, r_f, _ = train_encoder(tr[fold != f].reset_index(drop=True), seed=f + 1)
        oof.append({"fold": f, "val_ndcg_by_epoch": r_f.val_metric_by_epoch, "best_epoch": r_f.best_epoch})
        enc_folds.append(e_f)
    rep["two_tower"] = {"pairs": tt.pairs, "hard_negative_share": hn_share, "seconds": tt.seconds,
                        "loss_by_epoch": tt.loss_by_epoch, "val_ndcg_by_epoch": tt.val_metric_by_epoch,
                        "best_epoch": tt.best_epoch, "out_of_fold_encoders": oof}

    # ---- features
    log.info("building features")
    fb = FeatureBuilder(products, enc)
    t0 = time.time()
    parts = []
    for f, e_f in enumerate(enc_folds):
        m = fold == f
        pv_f = e_f.encode(product_text(products), "product")
        Xf = fb.build(tr[m].reset_index(drop=True), encoder=e_f, pvec=pv_f)
        Xf.index = np.flatnonzero(m)
        parts.append(Xf)
        del pv_f
    Xtr = pd.concat(parts).sort_index().reset_index(drop=True)
    # persisted so build_serving.py can train its ranker on the same leakage-free dense scores
    pd.DataFrame({"query_id": tr.query_id.values, "product_id": tr.product_id.values,
                  "two_tower_cos_oof": Xtr.two_tower_cos.values}).to_parquet(out / "oof_two_tower_train.parquet")
    Xva, Xte = fb.build(va), fb.build(te)
    rep["feature_seconds"] = time.time() - t0
    ytr, yva = tr.grade.values, va.grade.values
    gtr, gva = group_sizes(tr), group_sizes(va)
    # in-sample dense features too, to quantify the leakage that cross-fitting removes
    Xtr_leaky = fb.build(tr)

    # ---- unsupervised baselines (scores straight from one signal)
    scores = {"random": np.random.default_rng(1).random(len(te)),
              "bm25_title": Xte.bm25_title.values,
              "bm25f_sum": (Xte.bm25_title + 0.5 * Xte.bm25_brand + 0.3 * Xte.bm25_color + 0.3 * Xte.bm25_bullets).values,
              "bm25_all_fields": Xte.bm25_all.values,
              "two_tower_cosine": Xte.two_tower_cos.values}
    rr = pd.DataFrame({"q": te.query_id, "a": Xte.bm25_title, "b": Xte.two_tower_cos})
    ra = rr.groupby("q").a.rank(ascending=False, method="first")
    rb = rr.groupby("q").b.rank(ascending=False, method="first")
    scores["rrf_bm25_two_tower"] = (1 / (60 + ra) + 1 / (60 + rb)).values

    # ---- LightGBM LambdaMART + ablations
    log.info("training LightGBM LambdaMART (full + ablations)")
    models, imp = {}, None
    variants = {"lgbm_lambdamart_all_features": None}
    for grp, cols in fb.GROUPS.items():
        variants[f"lgbm_without_{grp}"] = [c for c in fb.NAMES if c not in cols]
    timing = {}
    b_leak, _ = train_lgb(Xtr_leaky, ytr, gtr, Xva, yva, gva)
    scores["lgbm_all_features_in_sample_dense_LEAKY"] = b_leak.predict(Xte, num_iteration=b_leak.best_iteration)
    timing["lgbm_all_features_in_sample_dense_LEAKY"] = {"trees": b_leak.best_iteration}
    for name, cols in variants.items():
        t0 = time.time()
        b, cols = train_lgb(Xtr, ytr, gtr, Xva, yva, gva, cols)
        timing[name] = {"seconds": time.time() - t0, "trees": b.best_iteration}
        scores[name] = b.predict(Xte[cols], num_iteration=b.best_iteration)
        models[name] = b
        if cols is None or name == "lgbm_lambdamart_all_features":
            g = b.feature_importance("gain")
            imp = sorted(zip(cols, (g / g.sum()).round(4).tolist()), key=lambda t: -t[1])
    models["lgbm_lambdamart_all_features"].save_model(str(out / "lgbm_ranker.txt"),
                                                      num_iteration=models["lgbm_lambdamart_all_features"].best_iteration)
    rep["lgbm"] = {"params": {k: v for k, v in LGB_PARAMS.items()}, "training": timing, "feature_importance_gain": imp}

    # ---- from-scratch LambdaMART on identical features (implementation cross-check)
    log.info("training from-scratch LambdaMART on the same features")
    t0 = time.time()
    off_tr = np.concatenate([[0], np.cumsum(gtr)])
    off_va = np.concatenate([[0], np.cumsum(gva)])
    own = LambdaMART(n_trees=60 if quick else 300, learning_rate=0.1, max_depth=6, min_samples_leaf=50,
                     subsample=0.8, early_stopping=40, label_gain=OFFICIAL_GAIN, ndcg_k=10).fit(
        Xtr.values, ytr.astype(float), off_tr, X_val=Xva.values, y_val=yva.astype(float), val_offsets=off_va,
        log=lambda s: log.info(s))
    scores["own_lambdamart_same_features"] = own.predict(Xte.values)
    timing["own_lambdamart_same_features"] = {"seconds": time.time() - t0, "trees": len(own.trees)}

    # ---- evaluate everything on the official test split
    per = {name: evaluate(te, s) for name, s in scores.items()}
    rep["test"] = {name: {m: dict(zip(["mean", "ci_low", "ci_high"], bootstrap_ci(v, n_boot=1000)))
                          for m, v in mets.items()} for name, mets in per.items()}
    base = per["lgbm_lambdamart_all_features"]["ndcg"]
    rep["paired_vs_lgbm_all"] = {name: paired_bootstrap(per[name]["ndcg"], base, n_boot=1000)
                                 for name in per if name != "lgbm_lambdamart_all_features"}
    rep["seconds_total"] = time.time() - t_all
    (out / "ranking_report.json").write_text(json.dumps(rep, indent=2, default=float))
    np.savez_compressed(out / "per_query_test_metrics.npz",
                        **{f"{n}__{m}": v for n, d in per.items() for m, v in d.items()})
    return rep


def markdown(rep: dict) -> str:
    rows = sorted(rep["test"].items(), key=lambda kv: kv[1]["ndcg"]["mean"])
    lines = ["| System | NDCG (official, 95% CI) | NDCG@10 | MRR@10 | P@5 | Recall@10 |", "|---|---|---|---|---|---|"]
    for name, m in rows:
        n = m["ndcg"]
        lines.append(f"| `{name}` | {n['mean']:.4f} ({n['ci_low']:.4f}-{n['ci_high']:.4f}) | {m['ndcg@10']['mean']:.4f} | "
                     f"{m['mrr@10']['mean']:.4f} | {m['p@5']['mean']:.4f} | {m['recall@10']['mean']:.4f} |")
    lines += ["", "| vs `lgbm_lambdamart_all_features` (official NDCG) | Delta | 95% CI | p |", "|---|---|---|---|"]
    for k, v in sorted(rep["paired_vs_lgbm_all"].items(), key=lambda kv: kv[1]["delta"]):
        lines.append(f"| `{k}` | {-v['delta']:+.4f} | {-v['ci_high']:+.4f} to {-v['ci_low']:+.4f} | {v['p_value']:.4f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/esci")
    ap.add_argument("--out", default="artifacts/esci")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    rep = run(Path(a.data), Path(a.out), a.epochs, a.quick)
    md = markdown(rep)
    (Path(a.out) / "ranking_report.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
