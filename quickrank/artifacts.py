"""Load a trained engine from an artifacts directory (used by evaluation and the API)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from quickrank.engine import SearchEngine
from quickrank.personalization.profiles import BehaviourStats
from quickrank.ranking.features import ProductTable, register_types
from quickrank.ranking.lambdamart import CompiledForest
from quickrank.retrieval.bm25 import BM25F
from quickrank.retrieval.dense import IVFIndex, product_text
from quickrank.retrieval.hybrid import HybridRetriever
from quickrank.storage import db
from quickrank.text.query_understanding import QueryUnderstanding


@dataclass
class Bundle:
    engine: SearchEngine
    products: pd.DataFrame
    models: dict
    retrieval: dict
    n_users: int
    n_stores: int


def load_bundle(art: str | Path, active_model: str = "ltr_clicks_ipw") -> Bundle:
    art = Path(art)
    conn = db.connect(art / "quickrank.db")
    products = db.read_products(conn)
    n_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    n_stores = conn.execute("SELECT COUNT(*) FROM stores").fetchone()[0]
    conn.close()
    r = joblib.load(art / "models" / "retrieval.joblib")
    register_types(r["types"])
    n_types, n_cats = len(r["types"]), len(r["categories"])
    n_brands = int(products.brand_id.max()) + 1
    stats = BehaviourStats(n_users, len(products), n_brands, n_cats, n_types, products.brand_id.values,
                           products.cat_id.values, products.type_id.values, ~products.veg.values.astype(bool))
    saved = np.load(art / "models" / "behaviour_stats.npz")
    for k in saved.files:
        setattr(stats, k, saved[k].copy())
    stats.global_ctr = float(stats.clicks.sum() / max(stats.exp_exam.sum(), 1e-9))
    stats.global_cvr = float(stats.buys.sum() / max(stats.clicks.sum(), 1e-9))
    bm25 = BM25F(products)
    retriever = HybridRetriever(bm25, r["encoder"], r["ivf"], r["prod_vecs"], products.cat_id.values, r["popularity"])
    qu = QueryUnderstanding(products, r["categories"], spell=True)
    pt = ProductTable(products, n_types, n_cats)
    models = {p.stem: CompiledForest.from_json(p.read_text()) for p in sorted((art / "models").glob("*.json"))}
    engine = SearchEngine(qu, retriever, pt, stats, r["qclf"], models.get(active_model))
    return Bundle(engine, products, models, r, n_users, n_stores)


def lsa_retriever(bundle: Bundle) -> HybridRetriever:
    """Retriever using the *untuned* LSA encoder, for the dense-baseline comparison."""
    enc = bundle.retrieval["encoder_lsa"]
    vecs = enc.encode(product_text(bundle.products))
    ivf = IVFIndex(48).build(vecs)
    base = bundle.engine.retriever
    return HybridRetriever(base.bm25, enc, ivf, vecs, base.cat_ids, base.popularity)
