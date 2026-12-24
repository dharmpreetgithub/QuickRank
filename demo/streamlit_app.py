"""QuickRank public demo for Streamlit Community Cloud.

This page is the *public demo only*. The production interface is the FastAPI service in
quickrank/serving/app.py (Docker image, CI-tested); it is not exposed by this host.

Both engines run in this process from the published `artifacts-v2` release:
  * Amazon catalog (real data): LiteCatalogEngine — the same 1,215,854 products, BM25 + FAISS + LightGBM,
    verified to return identical results to the FastAPI CatalogEngine (scripts/compare_lite.py).
  * Dark store (simulated): the same SearchEngine the API serves, with this visitor's own stock sandbox.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

RELEASE = "artifacts-v2"
URL = f"https://github.com/dharmpreetgithub/QuickRank/releases/download/{RELEASE}/quickrank-artifacts.tar.gz"
SHA256 = "42f05385d26eaacaa39de857811182355c49d482fa92e351abeac7bbe71cb803"
DATA = Path(os.getenv("QR_DEMO_DATA", Path.home() / ".cache" / "quickrank" / RELEASE))

st.set_page_config(page_title="QuickRank — product search demo", layout="wide")


class _HashingReader:
    """Wraps the download so the SHA-256 is computed while tar extracts (no temporary tarball on disk)."""

    def __init__(self, raw):
        self.raw, self.h, self.n = raw, hashlib.sha256(), 0

    def read(self, size=-1):
        b = self.raw.read(size)
        self.h.update(b)
        self.n += len(b)
        return b


def ensure_artifacts() -> Path:
    done = DATA / ".verified"
    if done.exists():
        return DATA
    DATA.mkdir(parents=True, exist_ok=True)
    with st.status(f"First start: downloading the {RELEASE} model release (1.3 GB, verified by SHA-256)…",
                   expanded=True) as s:
        t0 = time.time()
        with urllib.request.urlopen(URL, timeout=60) as r:
            src = _HashingReader(r)
            with tarfile.open(fileobj=src, mode="r|gz") as tar:
                for m in tar:
                    if m.name.startswith(("quickcommerce/", "catalog/", "esci/")):
                        tar.extract(m, DATA, filter="data")
            while src.read(1 << 20):     # hash any trailing bytes
                pass
        if src.h.hexdigest() != SHA256:
            raise RuntimeError(f"release checksum mismatch ({src.h.hexdigest()}); refusing to serve it")
        done.write_text(SHA256)
        s.update(label=f"Release verified ({src.n:,} bytes, {time.time() - t0:.0f} s)", state="complete")
    return DATA


@st.cache_resource(show_spinner="Loading the 1.2M-product catalog engine…")
def catalog_engine(d: str):
    from quickrank.serving.catalog_lite import LiteCatalogEngine
    return LiteCatalogEngine(d)


@st.cache_resource(show_spinner="Loading the dark-store engine…")
def darkstore(d: str):
    from quickrank.artifacts import load_bundle
    from quickrank.serving.app import _personas
    from quickrank.storage import db
    b = load_bundle(d)
    conn = db.connect(f"{d}/quickrank.db")
    qty, _ = db.read_inventory(conn, b.n_stores, len(b.products))
    stores = {int(i): f"{n}, {c}" for i, n, c in conn.execute("SELECT store_id, name, city FROM stores ORDER BY store_id")}
    conn.close()
    return b, qty, stores, _personas(b)


def product_row(p, pid: int, qty_row) -> dict:
    r = p.iloc[pid]
    return {"product": r.title, "brand": r.brand, "category": r.category, "size": r.size_text,
            "price (₹)": float(r.price), "veg": bool(r.veg), "in stock": bool(qty_row[pid] > 0), "id": int(pid)}


def catalog_tab(eng):
    st.subheader("Amazon catalog — real data")
    st.caption(f"{eng.size:,} US products from the Amazon Shopping Queries (ESCI) dataset. BM25 and a two-tower "
               "encoder over FAISS retrieve 200 candidates each; reciprocal-rank fusion keeps 100; a LightGBM "
               "LambdaMART ranker trained on human relevance labels orders them.")
    q = st.text_input("Search the Amazon catalog", "wireless earbuds for running", key="cat_q", max_chars=100)
    k = st.slider("Results", 5, 30, 10, key="cat_k")
    if q.strip():
        r = eng.search(q.strip(), k=k)
        t = r["timings_ms"]
        st.write(f"**{r['n_candidates']} candidates**, ranked by `{r['model']}` in {t['total']:.0f} ms "
                 f"(BM25 {t['bm25']:.0f} · dense {t['dense']:.0f} · fusion {t['fuse']:.1f} · re-rank {t['rerank']:.0f} ms)")
        st.dataframe([{"#": i + 1, "title": h["title"], "brand": h["brand"], "colour": h["color"],
                       "score": round(h["score"], 4), "found by": " + ".join(h["retrieved_by"]),
                       "ASIN": h["product_id"]} for i, h in enumerate(r["results"])],
                     hide_index=True, width="stretch")


def darkstore_tab(b, base_qty, stores, personas):
    st.subheader("Dark store — simulated data")
    st.caption("A seeded quick-commerce world (3,355 SKUs, 24 stores). Query understanding fixes typos and Hinglish, "
               "retrieval is hybrid, and a click-debiased LambdaMART personalises and demotes out-of-stock items. "
               "All users, stock and clicks here are simulated.")
    c1, c2, c3 = st.columns([3, 2, 2])
    q = c1.text_input("Search the dark store", "doodh 1 litre", key="ds_q", max_chars=100)
    store = c2.selectbox("Store", list(stores), format_func=lambda i: stores[i], key="ds_store")
    persona = c3.selectbox("Shopper", list(personas), format_func=lambda p: personas[p]["label"], key="ds_persona")
    # each visitor gets a private copy of the store's stock; nothing is written back
    sand = st.session_state.setdefault("stock", {})
    if store not in sand:
        sand[store] = base_qty[store].copy()
    qty = sand[store]
    if not q.strip():
        return
    eng = b.engine
    stock = qty > 0
    res = eng.search(q.strip(), personas[persona]["user_id"], stock, 10, "ltr", "demote", None)
    pq = res.parsed
    cat = b.retrieval["categories"][pq.category_id] if pq.category_id is not None else None
    bits = [f"understood as **{pq.rewritten}**"]
    if pq.corrections:
        bits.append("corrected " + ", ".join(f"{a} → {c}" for a, c in pq.corrections.items()))
    if cat:
        bits.append(f"category {cat}")
    if pq.size is not None:
        bits.append(f"size {pq.size.value:g} {pq.size.unit}")
    st.write(" · ".join(bits) + f" · {res.timings_ms.get('total', 0):.0f} ms")
    rows = [product_row(b.products, int(p), qty) | {"score": round(float(res.scores[i]), 4)}
            for i, p in enumerate(res.ids)]
    st.dataframe(rows, hide_index=True, width="stretch")
    shown = {int(x) for x in res.ids}
    for p in [int(x) for x in res.unavailable_exact if int(x) not in shown][:2]:
        subs = eng.substitutes(p, stock, 2)
        st.info(f"Out of stock: {b.products.iloc[p].title}. In-stock substitutes: "
                + "; ".join(b.products.iloc[int(s)].title for s in subs))
    with st.expander("Try stock-aware ranking: take a product out of stock in this store (only for you)"):
        pick = st.selectbox("Product", [int(x) for x in res.ids], key="ds_pick",
                            format_func=lambda i: b.products.iloc[i].title)
        c1, c2 = st.columns(2)
        if c1.button("Set out of stock", key="ds_oos"):
            qty[pick] = 0
            st.rerun()
        if c2.button("Reset this store", key="ds_reset"):
            sand[store] = base_qty[store].copy()
            st.rerun()


def about_tab(d: Path):
    import json
    st.subheader("What this demo is")
    st.markdown(
        "- **Hosting.** This public demo runs on Streamlit Community Cloud's free tier. It is a Streamlit page, "
        "not the QuickRank API: the FastAPI service (`/v1/search`, `/v1/catalog/search`, auth, metrics) runs from "
        "the project's Docker image and is not publicly exposed here.\n"
        "- **Same models.** Both tabs use the published `artifacts-v2` release. The catalog tab uses a memory-lean "
        "engine (`quickrank/serving/catalog_lite.py`) that was checked to return the same results as the API's engine.\n"
        "- **Real vs simulated.** The Amazon catalog and its relevance labels are real; the dark store, its users, "
        "stock and clicks are simulated.\n"
        "- **Cold starts.** After 12 hours without visitors the host puts the app to sleep; the next visit wakes it.")
    rep = d / "catalog" / "serving_report.json"
    if rep.exists():
        e = json.loads(rep.read_text())
        st.write("**Measured on ESCI test queries** (from the release's own report):")
        st.write(f"- serving ranker NDCG: {e['serving_ranker']['test']['ndcg']['mean']:.4f}")
        e2e = e["end_to_end"]
        st.write(f"- end-to-end NDCG@10 over the full catalog: retrieval only "
                 f"{e2e['retrieval_only_rrf']['ndcg@10']['mean']:.4f} → with re-ranking "
                 f"{e2e['retrieval_plus_lgbm_rerank']['ndcg@10']['mean']:.4f} ({e2e['n_queries']:,} queries)")
    st.markdown("Source, evaluation and API docs: [github.com/dharmpreetgithub/QuickRank]"
                "(https://github.com/dharmpreetgithub/QuickRank)")


def main():
    st.title("QuickRank")
    st.write("Stock-aware, personalised product search — real Amazon catalog and a simulated dark store.")
    d = ensure_artifacts()
    eng = catalog_engine(str(d / "catalog"))
    b, qty, stores, personas = darkstore(str(d / "quickcommerce"))
    t1, t2, t3 = st.tabs(["Amazon catalog (real)", "Dark store (simulated)", "About"])
    with t1:
        catalog_tab(eng)
    with t2:
        darkstore_tab(b, qty, stores, personas)
    with t3:
        about_tab(d)


main()
