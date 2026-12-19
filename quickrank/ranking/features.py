"""Feature construction for the ranking stage.

This single function is used for offline training, offline evaluation and the
online service, which is the simplest reliable defence against
training/serving skew.

Availability is deliberately *not* a model feature: whether an item can be
delivered in 10 minutes is a hard business constraint enforced after scoring
(see engine.py), not something a model should trade off against relevance.
The `in_stock` argument is kept in the signature for future soft signals such
as low-stock quantity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quickrank.personalization.profiles import BehaviourStats
from quickrank.ranking.query_classifier import QueryTypeClassifier
from quickrank.retrieval.hybrid import Candidates
from quickrank.text.normalize import tokenize
from quickrank.text.query_understanding import ParsedQuery

FEATURE_GROUPS = {
    "retrieval": ["bm25", "bm25_rank_inv", "dense_cos", "dense_rank_inv", "rrf"],
    "query_understanding": ["type_hint_match", "qclf_type_prob", "qclf_cat_prob", "brand_in_query", "brand_match",
                            "size_in_query", "size_match", "size_log_ratio", "variant_overlap", "cat_query_match",
                            "n_query_tokens", "spell_corrected"],
    "item": ["log_price", "price_z_in_type", "coec_ctr", "cvr", "log_exp_exam", "log_buys", "nonveg"],
    "personalization": ["u_brand_buy_aff", "u_brand_click_aff", "u_type_rebuy", "u_nonveg_rate", "u_nonveg_conflict",
                        "u_history"],
}
FEATURE_NAMES = [f for g in FEATURE_GROUPS.values() for f in g]


class ProductTable:
    """Columnar, read-only product attributes needed at ranking time."""

    def __init__(self, products: pd.DataFrame, n_types: int, n_cats: int):
        self.type_id = products.type_id.values.astype(np.int64)
        self.cat_id = products.cat_id.values.astype(np.int64)
        self.brand_id = products.brand_id.values.astype(np.int64)
        self.size_base = products.size_base.values.astype(np.float64)
        self.size_unit = products.size_unit.values
        self.nonveg = (~products.veg.values.astype(bool)).astype(np.float64)
        price = products.price.values.astype(np.float64)
        self.log_price = np.log1p(price)
        mu = pd.Series(self.log_price).groupby(self.type_id).transform("mean").values
        sd = pd.Series(self.log_price).groupby(self.type_id).transform("std").fillna(1.0).values
        self.price_z = (self.log_price - mu) / np.maximum(sd, 1e-3)
        self.variant_tokens = [frozenset(tokenize(v)) for v in products.variant.values]
        self.type_to_cat = np.zeros(n_types, dtype=np.int64)
        self.type_to_cat[self.type_id] = self.cat_id
        self.n_cats = n_cats


def build_features(pq: ParsedQuery, cand: Candidates, pt: ProductTable, stats: BehaviourStats,
                   in_stock: np.ndarray, user: int | None, qclf: QueryTypeClassifier | None,
                   qclf_proba: np.ndarray | None = None) -> np.ndarray:
    ids = cand.ids
    n = len(ids)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    ones = np.ones(n)
    # ---- retrieval
    bm_rank_inv = np.where(cand.bm25_rank > 0, 1.0 / np.maximum(cand.bm25_rank, 1), 0.0)
    dense_rank_inv = np.where(cand.dense_rank > 0, 1.0 / np.maximum(cand.dense_rank, 1), 0.0)
    # ---- query understanding
    t = pt.type_id[ids]
    c = pt.cat_id[ids]
    hint = np.isin(t, [_TYPE_INDEX.get(h, -1) for h in pq.type_hints]) if pq.type_hints else np.zeros(n, bool)
    if qclf_proba is None and qclf is not None:
        qclf_proba = qclf.proba(pq.rewritten or pq.normalized)
    if qclf_proba is not None:
        p_type = qclf_proba[t]
        p_cat = np.bincount(pt.type_to_cat, weights=qclf_proba, minlength=pt.n_cats)[c]
    else:
        p_type = p_cat = np.zeros(n)
    has_brand = 1.0 if pq.brand_ids else 0.0
    brand_match = np.isin(pt.brand_id[ids], pq.brand_ids).astype(float) if pq.brand_ids else np.zeros(n)
    if pq.size is not None:
        same_unit = pt.size_unit[ids] == pq.size.unit
        size_match = np.where(same_unit & (np.abs(pt.size_base[ids] - pq.size.value) < 1e-6), 1.0,
                              np.where(same_unit, -1.0, -0.5))
        size_ratio = np.where(same_unit, np.abs(np.log(pt.size_base[ids] / pq.size.value)), 3.0)
        has_size = 1.0
    else:
        size_match = np.zeros(n)
        size_ratio = np.zeros(n)
        has_size = 0.0
    qtok = set(pq.tokens)
    var_overlap = np.array([len(pt.variant_tokens[i] & qtok) / max(len(pt.variant_tokens[i]), 1) for i in ids])
    cat_match = (c == pq.category_id).astype(float) if pq.category_id is not None else np.zeros(n)
    # ---- item / behavioural
    item = stats.item_features(ids)
    user_f = stats.user_features(user, ids)
    X = np.column_stack([
        cand.bm25, bm_rank_inv, cand.dense, dense_rank_inv, cand.rrf * 60.0,
        hint.astype(float), p_type, p_cat, has_brand * ones, brand_match, has_size * ones, size_match, size_ratio,
        var_overlap, cat_match, len(pq.tokens) * ones, float(bool(pq.corrections)) * ones,
        pt.log_price[ids], pt.price_z[ids], item, pt.nonveg[ids],
        user_f,
    ])
    return X.astype(np.float32)


_TYPE_INDEX: dict[str, int] = {}


def register_types(types: list[str]) -> None:
    _TYPE_INDEX.clear()
    _TYPE_INDEX.update({t: i for i, t in enumerate(types)})

