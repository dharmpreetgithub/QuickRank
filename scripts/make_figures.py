"""README figures, generated only from the JSON reports (no hand-entered numbers).

  python scripts/make_figures.py --art artifacts --out docs/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, AQUA, ORANGE = "#257de0", "#00a383", "#e06d10"
GRAY, LIGHT, TEXT, TEXT2, GRID = "#a9a9a9", "#d6d6d6", "#191919", "#666666", "#ececec"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150,
                     "savefig.bbox": "tight"})


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def hbars(ax, names, means, lo, hi, colors, xlim, fmt="{:.3f}"):
    y = np.arange(len(names))[::-1]
    ax.barh(y, means, xerr=[np.array(means) - lo, hi - np.array(means)], color=colors, height=0.62,
            error_kw={"ecolor": TEXT2, "elinewidth": 1})
    ax.set_yticks(y, names)
    for yi, h in zip(y, hi):      # label sits past the CI whisker, never on it
        ax.text(h + (xlim[1] - xlim[0]) * 0.01, yi, fmt.format(means[list(y).index(yi)]), va="center", color=TEXT,
                fontsize=9)
    ax.set_xlim(*xlim)
    ax.grid(axis="y", visible=False)


def esci_ranking(r: dict, out: Path):
    order = ["random", "two_tower_cosine", "bm25_title", "bm25_all_fields", "rrf_bm25_two_tower",
             "lgbm_all_features_in_sample_dense_LEAKY", "lgbm_without_dense", "own_lambdamart_same_features",
             "lgbm_lambdamart_all_features"]
    label = {"random": "random order", "two_tower_cosine": "two-tower cosine only", "bm25_title": "BM25 (title)",
             "bm25_all_fields": "BM25 (all fields)", "rrf_bm25_two_tower": "RRF: BM25 + two-tower",
             "lgbm_all_features_in_sample_dense_LEAKY": "LightGBM, leaky dense features",
             "lgbm_without_dense": "LightGBM, no dense features",
             "own_lambdamart_same_features": "from-scratch LambdaMART (same features)",
             "lgbm_lambdamart_all_features": "LightGBM LambdaMART, cross-fitted (QuickRank)"}
    t = r["test"]
    order = [o for o in order if o in t]
    m = [t[o]["ndcg"]["mean"] for o in order]
    lo = np.array([t[o]["ndcg"]["ci_low"] for o in order])
    hi = np.array([t[o]["ndcg"]["ci_high"] for o in order])
    col = [BLUE if o == "lgbm_lambdamart_all_features" else (ORANGE if "LEAKY" in o else GRAY) for o in order]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    hbars(ax, [label[o] for o in order], m, lo, hi, col, (0.70, 0.89), "{:.4f}")
    ax.axvline(0.83, color=TEXT2, lw=1, ls="--")
    ax.text(0.8305, -0.75, "paper baseline 0.83", color=TEXT2, fontsize=8)
    ax.set_xlabel("NDCG, official ESCI Task 1 gains (95% bootstrap CI)")
    ax.set_title(f"Re-ranking real Amazon results: {r['data']['queries']['test']:,} test queries, human labels",
                 loc="left", color=TEXT, fontsize=11)
    fig.savefig(out / "esci_ranking.png")
    plt.close(fig)


def esci_retrieval(reps: list[tuple[str, dict]], out: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    styles = {"bm25": (GRAY, "s"), "hybrid_rrf_bm25_dense": (BLUE, "D")}
    for tag, r in reps:
        s = r["systems"]
        ivf = [k for k in s if k.startswith("dense_ivf")]
        ax.plot([s[k]["latency_ms"]["p50"] for k in ivf], [s[k]["recall@100"]["mean"] for k in ivf], "-o",
                color=AQUA if "retrieval" in tag else LIGHT, lw=2, ms=6, mec="white", mew=1.5,
                label=f"dense IVF, {tag} (nprobe 8/32/128)")
    r = reps[-1][1]["systems"]
    for k, (c, mk) in styles.items():
        ax.plot(r[k]["latency_ms"]["p50"], r[k]["recall@100"]["mean"], mk, color=c, ms=8, mec="white", mew=1.5,
                label={"bm25": "BM25", "hybrid_rrf_bm25_dense": "hybrid RRF (BM25 + dense)"}[k])
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 1, 2, 3, 5], ["0.3", "0.5", "1", "2", "3", "5"])
    ax.minorticks_off()
    ax.set_xlabel("p50 latency per query (ms, log scale)")
    ax.set_ylabel("Recall@100 of judged Exact products")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"Finding candidates in {reps[-1][1]['corpus_size']:,} products", loc="left", color=TEXT, fontsize=11)
    fig.savefig(out / "esci_retrieval.png")
    plt.close(fig)


def sim(ev: dict, out: Path):
    names = list(ev["systems"])
    m = [ev["systems"][n]["ndcg"]["mean"] for n in names]
    lo = np.array([ev["systems"][n]["ndcg"]["ci95"][0] for n in names])
    hi = np.array([ev["systems"][n]["ndcg"]["ci95"][1] for n in names])
    col = [BLUE if n == "quickrank" else (LIGHT if n == "ltr_oracle_labels" else GRAY) for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    hbars(ax, names, m, lo, hi, col, (0, 1))
    ax.set_xlabel("NDCG@10 vs simulator ground truth (95% bootstrap CI)")
    ax.set_title(f"Stock, position bias, personalisation: simulated shoppers, {ev['n_sessions']:,} test searches",
                 loc="left", color=TEXT, fontsize=11)
    fig.savefig(out / "sim_ranking.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    art, out = Path(a.art), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (r := load(art / "esci" / "ranking_report.json")):
        esci_ranking(r, out)
    reps = [(t, x) for t, p in [("re-ranking encoder", "retrieval_report_rerank_encoder.json"),
                                ("retrieval encoder", "retrieval_report.json")] if (x := load(art / "esci" / p))]
    if reps:
        esci_retrieval(reps, out)
    if (ev := load(art / "quickcommerce" / "eval_report.json")):
        sim(ev, out)
    print("figures in", out, sorted(p.name for p in out.glob("*.png")))


if __name__ == "__main__":
    main()
