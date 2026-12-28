"""Offline evaluation of the co-purchase recommender on held-out days of the simulated logs.

    python scripts/eval_copurchase.py --db <release>/quickcommerce/quickrank.db --out docs/COPURCHASE_EVAL

Protocol. Baskets are shopper-days. Days 0-15 train, days 16-19 validate (pick λ, ε on the 'any' task), then the model is refit
on days 0-19 and scored once on days 20-23. In every test basket of 2+ products one product is held out
(seeded) and the rest is the query. Two tasks:
  * any: the held-out product can be anything (other products of the same type count too);
  * cross-type: only baskets where the held-out product's type is not in the query, and recommendations
    exclude the query's types, as the storefront's "frequently bought together" shelf does.
Metrics: hit@10 and MRR@10, 95% bootstrap CIs over baskets, paired bootstrap against popularity and against
the same-type baseline.
Results are about simulated shoppers, not real ones.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np

from quickrank.recommend.copurchase import CoPurchase, baskets_from_db


def item_types(conn, n: int) -> np.ndarray:
    t = np.zeros(n, int)
    for pid, tid in conn.execute("SELECT product_id, type_id FROM products"):
        t[pid] = tid
    return t


def cases(baskets, types, cross: bool, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = []
    for b in baskets:
        b = list(dict.fromkeys(b))
        if len(b) < 2:
            continue
        h = b[int(rng.integers(len(b)))]
        q = [x for x in b if x != h]
        if cross and types[h] in set(types[q]):
            continue
        out.append((q, h))
    return out


def rank_metrics(rank_fn, cs, k=10):
    hit, rr = [], []
    for q, h in cs:
        top = rank_fn(q)[:k]
        r = top.index(h) + 1 if h in top else 0
        hit.append(1.0 if r else 0.0)
        rr.append(1.0 / r if r else 0.0)
    return np.array(hit), np.array(rr)


def boot(x, n=2000, seed=1):
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def paired(a, b, n=2000, seed=2):
    rng = np.random.default_rng(seed)
    d = a - b
    m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    p = float(min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean())))
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), p


def systems(model, types, pop, cross):
    n = len(types)

    def mask_types(q):
        return np.isin(types, types[q]) if cross else np.zeros(n, bool)

    def popularity(q):
        s = pop.astype(float).copy()
        s[q] = -np.inf
        s[mask_types(q)] = -np.inf
        return [int(i) for i in np.argsort(-s, kind="stable")[:10]]

    def same_type(q):                                  # strongest simple baseline: popular products of the query's types
        s = pop.astype(float) + np.isin(types, types[q]) * 10.0
        s[q] = -np.inf
        s[mask_types(q)] = -np.inf
        return [int(i) for i in np.argsort(-s, kind="stable")[:10]]
    popularity.same_type = same_type

    def same_type_plus(alpha):                         # the baseline, re-ordered by item co-purchase
        def f(q):
            qq = np.zeros(n, np.float32)
            qq[q] = 1
            s = pop.astype(float) + np.isin(types, types[q]) * 10.0 + alpha * np.asarray(model.item_cos.T @ qq).ravel()
            s[q] = -np.inf
            s[mask_types(q)] = -np.inf
            return [int(i) for i in np.argsort(-s, kind="stable")[:10]]
        return f
    popularity.same_type_plus = same_type_plus

    def make(lam, eps, item=True):
        def f(q):
            m = model
            old = (m.lam, m.eps)
            m.lam, m.eps = lam, eps
            if item:
                s = m.scores(q)
            else:
                tq = np.zeros(m.n_types)
                tq[list(set(types[q]))] = 1
                s = lam * (tq @ m.type_cos)[types] * m.share + eps * m.pop
                s[q] = -np.inf
            m.lam, m.eps = old
            s[mask_types(q)] = -np.inf
            return [int(i) for i in np.argsort(-s, kind="stable")[:10]]
        return f
    return popularity, make


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--out", default="docs/COPURCHASE_EVAL")
    a = ap.parse_args()
    conn = sqlite3.connect(a.db)
    n = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    types = item_types(conn, n)
    rep = {"protocol": __doc__.split("Protocol.")[1].strip(), "grid": {}, "test": {}}

    # ---- choose λ, ε on validation days (train 0-15, validate 16-19)
    tr, va = baskets_from_db(conn, max_day=15), baskets_from_db(conn, min_day=16, max_day=19)
    m = CoPurchase(n, types).fit(tr)
    pop = m.pop
    best = None
    for cross in (False, True):
        cs = cases(va, types, cross)
        _, make = systems(m, types, pop, cross)
        for lam in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            for eps in (0.0, 1e-3, 1e-2):
                h, _ = rank_metrics(make(lam, eps), cs)
                rep["grid"][f"{'cross' if cross else 'any'} lam={lam} eps={eps}"] = round(float(h.mean()), 4)
    # one setting for both tasks: best mean validation hit@10 over the two tasks
    keys = {(float(k.split("lam=")[1].split()[0]), float(k.split("eps=")[1])) for k in rep["grid"]}
    best = max(sorted(keys), key=lambda le: rep["grid"][f"any lam={le[0]} eps={le[1]}"])   # the shelf's task
    cs = cases(va, types, False)
    p0, _ = systems(m, types, pop, False)
    alphas = {al: float(rank_metrics(p0.same_type_plus(al), cs)[0].mean()) for al in (0.25, 0.5, 1.0, 2.0)}
    alpha = max(alphas, key=alphas.get)
    rep["grid"].update({f"same type + co-purchase alpha={k}": round(v, 4) for k, v in alphas.items()})
    rep["chosen"] = {"lam": best[0], "eps": best[1], "alpha": alpha}

    # ---- refit on 0-19, test once on 20-23
    tr, te = baskets_from_db(conn, max_day=19), baskets_from_db(conn, min_day=20)
    m = CoPurchase(n, types, lam=best[0], eps=best[1]).fit(tr)
    for cross in (False, True):
        cs = cases(te, types, cross)
        popularity, make = systems(m, types, m.pop, cross)
        res = {"popularity": rank_metrics(popularity, cs),
               "same type, by popularity": rank_metrics(popularity.same_type, cs),
               f"same type + item co-purchase (α={alpha})": rank_metrics(popularity.same_type_plus(alpha), cs),
               "type co-purchase only": rank_metrics(make(best[0] or 1.0, best[1], item=False), cs),
               "item co-purchase only": rank_metrics(make(0.0, best[1]), cs),
               "co-purchase (item + type)": rank_metrics(make(best[0], best[1]), cs)}
        task = "cross-type" if cross else "any"
        rep["test"][task] = {"baskets": len(cs), "systems": {
            k: {"hit@10": boot(h), "mrr@10": boot(r)} for k, (h, r) in res.items()},
            "vs popularity (hit@10)": {k: paired(res[k][0], res["popularity"][0]) for k in res if k != "popularity"},
            "vs same type (hit@10)": {k: paired(res[k][0], res["same type, by popularity"][0])
                                      for k in res if k not in ("popularity", "same type, by popularity")}}
    Path(a.out + ".json").write_text(json.dumps(rep, indent=1))
    lines = ["# Co-purchase recommender: offline evaluation", "", rep["protocol"], "",
             f"Chosen on validation days: λ = {best[0]}, ε = {best[1]}, α = {alpha}.", ""]
    for task, t in rep["test"].items():
        lines += [f"## Task: {task} ({t['baskets']:,} test baskets)", "",
                  "| System | hit@10 (95% CI) | MRR@10 |", "|---|---|---|"]
        for k, v in t["systems"].items():
            h, r = v["hit@10"], v["mrr@10"]
            lines.append(f"| {k} | {h[0]:.4f} ({h[1]:.4f}-{h[2]:.4f}) | {r[0]:.4f} |")
        lines += ["", "| vs popularity | Δ hit@10 | 95% CI | p |", "|---|---|---|---|"]
        for k, (d, lo, hi, p) in t["vs popularity (hit@10)"].items():
            lines.append(f"| {k} | {d:+.4f} | {lo:+.4f} to {hi:+.4f} | {p:.4f} |")
        lines += ["", "| vs same type, by popularity | Δ hit@10 | 95% CI | p |", "|---|---|---|---|"]
        for k, (d, lo, hi, p) in t["vs same type (hit@10)"].items():
            lines.append(f"| {k} | {d:+.4f} | {lo:+.4f} to {hi:+.4f} | {p:.4f} |")
        lines.append("")
    Path(a.out + ".md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
