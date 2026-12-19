"""Behavioural statistics: item engagement (position-debiased) and user profiles.

Both are updated incrementally from interaction events, so the same object
serves offline replay (point-in-time correct features for training) and the
online service (fed by the event stream).

Item CTR uses COEC (clicks over expected clicks): each impression contributes
its examination propensity rather than 1, so items that were simply shown low
on the page are not penalised for it.
"""
from __future__ import annotations

import numpy as np


class BehaviourStats:
    def __init__(self, n_users: int, n_products: int, n_brands: int, n_cats: int, n_types: int,
                 prod_brand: np.ndarray, prod_cat: np.ndarray, prod_type: np.ndarray, prod_nonveg: np.ndarray):
        self.prod_brand, self.prod_cat, self.prod_type = prod_brand, prod_cat, prod_type
        self.prod_nonveg = prod_nonveg.astype(np.float64)
        self.exp_exam = np.zeros(n_products)          # sum of propensities over impressions
        self.clicks = np.zeros(n_products)
        self.buys = np.zeros(n_products)
        self.u_brand_click = np.zeros((n_users, n_brands), dtype=np.float32)
        self.u_brand_buy = np.zeros((n_users, n_brands), dtype=np.float32)
        self.u_cat_click = np.zeros((n_users, n_cats), dtype=np.float32)
        self.u_cat_buy = np.zeros((n_users, n_cats), dtype=np.float32)
        self.u_type_buy = np.zeros((n_users, n_types), dtype=np.float32)
        self.u_nonveg_buy = np.zeros(n_users)
        self.u_buy = np.zeros(n_users)
        self.u_click = np.zeros(n_users)
        self.global_ctr = 0.05
        self.global_cvr = 0.3

    # --------------------------------------------------------------- update
    def update(self, user: np.ndarray, product: np.ndarray, propensity: np.ndarray, click: np.ndarray,
               buy: np.ndarray) -> None:
        """Vectorised batch update from impression rows."""
        np.add.at(self.exp_exam, product, propensity)
        np.add.at(self.clicks, product, click.astype(float))
        np.add.at(self.buys, product, buy.astype(float))
        c = click.astype(bool)
        b = buy.astype(bool)
        np.add.at(self.u_brand_click, (user[c], self.prod_brand[product[c]]), 1)
        np.add.at(self.u_cat_click, (user[c], self.prod_cat[product[c]]), 1)
        np.add.at(self.u_click, user[c], 1)
        np.add.at(self.u_brand_buy, (user[b], self.prod_brand[product[b]]), 1)
        np.add.at(self.u_cat_buy, (user[b], self.prod_cat[product[b]]), 1)
        np.add.at(self.u_type_buy, (user[b], self.prod_type[product[b]]), 1)
        np.add.at(self.u_nonveg_buy, user[b], self.prod_nonveg[product[b]])
        np.add.at(self.u_buy, user[b], 1)
        tot = self.exp_exam.sum()
        if tot > 0:
            self.global_ctr = float(self.clicks.sum() / tot)
        if self.clicks.sum() > 0:
            self.global_cvr = float(self.buys.sum() / self.clicks.sum())

    # ------------------------------------------------------------- features
    def item_features(self, pids: np.ndarray, alpha: float = 20.0) -> np.ndarray:
        coec = (self.clicks[pids] + alpha * self.global_ctr) / (self.exp_exam[pids] + alpha)
        cvr = (self.buys[pids] + 5 * self.global_cvr) / (self.clicks[pids] + 5)
        return np.column_stack([coec / max(self.global_ctr, 1e-6), cvr, np.log1p(self.exp_exam[pids]),
                                np.log1p(self.buys[pids])])

    def user_features(self, user: int, pids: np.ndarray) -> np.ndarray:
        if user is None or user < 0:
            z = np.zeros(len(pids))
            return np.column_stack([z, z, z, z, z, z])
        b, c, t = self.prod_brand[pids], self.prod_cat[pids], self.prod_type[pids]
        # smoothed share of this user's purchases (clicks) in the category that went to this brand
        buy_aff = (self.u_brand_buy[user, b] + 0.1) / (self.u_cat_buy[user, c] + 1.0)
        click_aff = (self.u_brand_click[user, b] + 0.1) / (self.u_cat_click[user, c] + 1.0)
        type_rebuy = np.log1p(self.u_type_buy[user, t])
        nonveg_rate = (self.u_nonveg_buy[user] + 0.5) / (self.u_buy[user] + 2.0)
        nonveg_conflict = self.prod_nonveg[pids] * (1.0 - nonveg_rate) * min(self.u_buy[user] / 10.0, 1.0)
        hist = np.full(len(pids), np.log1p(self.u_buy[user]))
        return np.column_stack([buy_aff, click_aff, type_rebuy, np.full(len(pids), nonveg_rate),
                                nonveg_conflict, hist])
