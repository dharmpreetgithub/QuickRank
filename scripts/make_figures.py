"""Static figures for the README, generated from the JSON reports (never hand-entered numbers)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2, GRID = "#b4b4b4", "#191919", "#666666", "#ececec"

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def ndcg_bars(ev: dict, out: Path):
    names = list(ev["systems"])
    means = [ev["systems"][n]["ndcg"]["mean"] for n in names]
    lo = [m - ev["systems"][n]["ndcg"]["ci95"][0] for n, m in zip(names, means)]
    hi = [ev["systems"][n]["ndcg"]["ci95"][1] - m for n, m in zip(names, means)]
    colors = [BLUE if n == "quickrank" else (GRAY if n != "ltr_oracle_labels" else "#d6d6d6") for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(names))[::-1]
    ax.barh(y, means, xerr=[lo, hi], color=colors, height=0.62, error_kw={"ecolor": TEXT2, "elinewidth": 1})
    ax.set_yticks(y, names)
    for yi, m in zip(y, means):
        ax.text(m + 0.012, yi, f"{m:.3f}", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("NDCG@10 on held-out days (95% bootstrap CI)")
    ax.set_title(f"Ranking quality vs baselines (simulator ground truth, {ev['n_sessions']:,} test searches)",
                 loc="left", color=TEXT, fontsize=11)
    ax.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)


def by_form(ev: dict, out: Path):
    forms = list(ev["by_query_form"])
    series = [("v0_production", GRAY), ("v1_hybrid_instock", AQUA), ("quickrank", BLUE)]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(forms))
    w = 0.26
    for i, (s, c) in enumerate(series):
        ax.bar(x + (i - 1) * (w + 0.02), [ev["by_query_form"][f][s] for f in forms], width=w, color=c, label=s)
    ax.set_xticks(x, [f"{f}\n(n={ev['by_query_form'][f]['n']})" for f in forms], fontsize=8)
    ax.set_ylabel("NDCG@10")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=9)
    ax.set_title("NDCG@10 by how the query was typed", loc="left", color=TEXT, fontsize=11)
    ax.grid(axis="x", visible=False)
    fig.savefig(out)
    plt.close(fig)


def propensity(pr: dict, out: Path):
    raw = np.array(pr["propensity"]["relative_ctr_by_position"])
    k = np.arange(1, len(raw) + 1)
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(k, k ** -1.0, color=GRAY, lw=2, label="simulator truth  k^-1.0")
    ax.plot(k, k ** -pr["propensity"]["eta_hat"], color=BLUE, lw=2,
            label=f"fitted  k^-{pr['propensity']['eta_hat']:.3f}")
    ax.plot(k, raw, "o", color=BLUE, ms=6, mec="white", mew=1.5, label="relative CTR, randomised slice")
    ax.set_xlabel("position")
    ax.set_ylabel("examination propensity (rel. to pos 1)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Position bias from {pr['propensity']['n_randomised_sessions']:,} randomised searches",
                 loc="left", color=TEXT, fontsize=11)
    fig.savefig(out)
    plt.close(fig)


def ann(bm: dict, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (label, rows) in zip(axes, bm["ann"].items()):
        probes = [k for k in rows if k.startswith("nprobe_")]
        lat = [rows[k]["p50_ms"] for k in probes]
        rec = [rows[k]["recall_at_100"] for k in probes]
        ax.plot(lat, rec, "-o", color=BLUE, lw=2, ms=6, mec="white", mew=1.5)
        for k, x_, y_ in zip(probes, lat, rec):
            ax.annotate(k.replace("nprobe_", "nprobe="), (x_, y_), textcoords="offset points", xytext=(4, -12),
                        fontsize=8, color=TEXT2)
        ax.axvline(rows["exact"]["p50_ms"], color=GRAY, lw=1.5, ls="--")
        ax.text(rows["exact"]["p50_ms"], 0.05, " exact", color=TEXT2, fontsize=8)
        ax.set_title(f"{label} ({rows['n_vectors']:,} vectors)", loc="left", color=TEXT, fontsize=10)
        ax.set_xlabel("p50 latency per query (ms)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("recall@100 vs exact")
    fig.savefig(out)
    plt.close(fig)


def importance(pr: dict, out: Path):
    imp = pr["models"]["ltr_clicks_ipw"]["feature_importance_gain"][:12][::-1]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh([n for n, _ in imp], [v for _, v in imp], color=BLUE, height=0.6)
    ax.set_xlabel("share of total split gain")
    ax.set_title("IPW LambdaMART: top features", loc="left", color=TEXT, fontsize=11)
    ax.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    art, out = Path(a.art), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = json.loads((art / "eval_report.json").read_text())
    pr = json.loads((art / "pipeline_report.json").read_text())
    ndcg_bars(ev, out / "ndcg_vs_baselines.png")
    by_form(ev, out / "ndcg_by_query_form.png")
    propensity(pr, out / "position_bias.png")
    importance(pr, out / "feature_importance.png")
    bp = art / "benchmark.json"
    if bp.exists():
        ann(json.loads(bp.read_text()), out / "ann_recall_latency.png")
    print("figures in", out)


if __name__ == "__main__":
    main()
