"""Storefront back end for the Streamlit demo: turns UI events into view models using the real engines.

No Streamlit in here, so it is unit-testable. Everything shown comes from the `artifacts-v2` release:
  * the dark store (simulated, shoppable): QuickRank's SearchEngine (query understanding, hybrid BM25 +
    dense retrieval, click-debiased LambdaMART, stock-aware demotion, substitutes), simulated prices and
    per-store stock;
  * the Amazon catalogue (real, 1,215,854 products, view only): LiteCatalogEngine (BM25 + two-tower/FAISS +
    reciprocal-rank fusion + LightGBM LambdaMART). The dataset has no prices or images, so these products
    cannot go into the cart.
Nothing is invented: there is no discount data, so no discounts; delivery fee and time are simulated and
labelled so by the UI.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DELIVERY_FEE = 25.0            # simulated
FREE_DELIVERY_FROM = 199.0     # simulated
DELIVERY_MINUTES = 10          # simulated
SORTS = ("relevance", "price_asc", "price_desc", "unit_price")
FILTER_KEYS = ("veg", "in_stock", "brand", "category", "type", "max_price")
CATEGORY_ORDER = ["fruits_vegetables", "dairy", "bakery", "staples", "snacks", "beverages", "instant_food",
                  "sweets_chocolates", "meat_eggs", "personal_care", "household", "baby_care"]


@dataclass
class Session:
    """Per-visitor state. Lives in st.session_state; never shared between visitors, never persisted."""
    store: int = 0
    persona: str = "regular"
    cart: dict[int, int] = field(default_factory=dict)        # product_id -> quantity
    recent: list[str] = field(default_factory=list)
    route: dict = field(default_factory=lambda: {"page": "home"})
    order: dict | None = None


class Shop:
    def __init__(self, bundle, base_qty: np.ndarray, stores: dict[int, str], personas: dict, catalog=None):
        self.b = bundle
        self.eng = bundle.engine
        self.p = bundle.products
        self.hidden = mispriced(bundle.products)   # simulator pricing bug, see mispriced()
        self.qty = base_qty.copy()                 # (n_stores, n_products), read-only
        self.qty[:, self.hidden] = 0
        self.stores = stores
        self.personas = personas
        self.catalog = catalog                     # LiteCatalogEngine or None
        p = self.p
        self.title = p.title.to_numpy(object)
        self.brand = p.brand.to_numpy(object)
        self.price = p.price.to_numpy(float)
        self.size = p.size_text.to_numpy(object)
        self.size_base = p.size_base.to_numpy(float)
        self.size_unit = p.size_unit.to_numpy(object)
        # the simulated catalogue marks some non-veg flavours veg ("Chicken Instant Noodles"); trust the title too
        from quickrank.data.catalog_checks import veg_contradictions
        self.veg = p.veg.to_numpy(bool) & ~veg_contradictions(p).to_numpy(bool)
        self.cat = p.category.to_numpy(object)
        self.type = p.type_display.to_numpy(object)
        self.type_id = p.type_id.to_numpy(int)
        self.type_key = p.type_key.to_numpy(object)
        self.cat_display = dict(zip(p.category, p.category_display))
        self.buys = np.asarray(self.eng.stats.buys, float)
        self._vocab = None
        self.store_meta = [{"id": int(i), "name": n.split(",")[0], "city": n.split(", ", 1)[-1],
                            "in_stock": int((self.qty[int(i)] > 0).sum())} for i, n in sorted(stores.items())]
        self.n_shown = int((~self.hidden).sum())
        self.metrics: dict = {}

    # ---- UI events ------------------------------------------------------------------------------------
    def handle(self, s: Session, evt: dict) -> str | None:
        """Apply one UI event to a visitor's session. Returns a message to show the visitor, if any.
        Raises ValueError with a visitor-readable message for actions that cannot be done."""
        t = evt.get("type")
        r = s.route
        if t == "nav":
            page = evt.get("page")
            if page == "category":
                if evt.get("key") not in self.cat_display:
                    raise ValueError("unknown category")
                s.route = {"page": "category", "key": str(evt["key"]), "sort": "relevance", "filters": {}}
            elif page == "product":
                pid = int(evt["id"])
                if not 0 <= pid < len(self.title):
                    raise ValueError("unknown product")
                s.route = {"page": "product", "id": pid}
            elif page in ("home", "checkout", "insights"):
                s.route = {"page": page}
        elif t == "search":
            s.route = {"page": "search", "q": str(evt.get("q", ""))[:100], "sort": "relevance", "filters": {},
                       "remember": not evt.get("live")}
        elif t == "refine" and r["page"] in ("search", "category"):
            sort = evt.get("sort") if evt.get("sort") in SORTS else "relevance"
            filters = {k: v for k, v in (evt.get("filters") or {}).items() if k in FILTER_KEYS and v}
            s.route = {**r, "sort": sort, "filters": filters, "remember": False}
        elif t == "cart_set":
            self.set_qty(s, int(evt["pid"]), int(evt["qty"]))
        elif t == "swap":
            self.swap(s, int(evt["pid"]))
        elif t == "set_store":
            sid = int(evt["store"])
            if sid not in self.stores:
                raise ValueError("unknown store")
            s.store = sid
            na = self.cart_view(s)["unavailable"]
            return f"Now shopping at {self.stores[sid]}." + (
                f" {na} cart item{'s are' if na > 1 else ' is'} not available here." if na else "")
        elif t == "set_persona":
            if evt.get("persona") not in self.personas:
                raise ValueError("unknown shopper")
            s.persona = evt["persona"]
            return f"Now shopping as: {self.personas[s.persona]['label']}"
        elif t == "place_order":
            self.place_demo_order(s)
            s.route = {"page": "order"}
        elif t == "clear_recent":
            s.recent.clear()
        return None

    def page(self, s: Session) -> dict:
        """The view model of the visitor's current page."""
        r = s.route
        p = r["page"]
        if p == "search":
            recent = list(s.recent)
            v = self.search(s, r["q"], r.get("sort", "relevance"), r.get("filters"))
            if not r.get("remember"):
                s.recent[:] = recent                 # as-you-type and refined searches don't go into history
            return v
        if p == "category":
            return self.category(s, r["key"], r.get("sort", "relevance"), r.get("filters"))
        if p == "product":
            return self.product(s, r["id"])
        if p == "checkout":
            return {"page": "checkout"}
        if p == "order":
            return {"page": "order", "order": s.order}
        if p == "insights":
            return {"page": "insights", "metrics": self.metrics}
        return self.home(s)

    # ---- small helpers ------------------------------------------------------------------------------
    def card(self, pid: int, store: int, qty_in_cart: int = 0) -> dict:
        pid = int(pid)
        left = int(self.qty[store, pid])
        return {"id": pid, "title": self.title[pid], "brand": self.brand[pid], "size": self.size[pid],
                "price": float(self.price[pid]), "veg": bool(self.veg[pid]), "category": self.cat[pid],
                "category_display": self.cat_display[self.cat[pid]], "type": self.type[pid], "type_key": self.type_key[pid],
                "in_stock": left > 0, "low_stock": 0 < left <= 3, "left": left, "in_cart": qty_in_cart}

    def cards(self, ids, s: Session) -> list[dict]:
        return [self.card(i, s.store, s.cart.get(int(i), 0)) for i in ids]

    def in_stock(self, store: int) -> np.ndarray:
        return self.qty[store] > 0

    def user(self, s: Session):
        return self.personas.get(s.persona, {}).get("user_id")

    def unit_price(self, pid: int) -> float:
        base = self.size_base[pid] if self.size_base[pid] > 0 else 1.0
        per = {"ml": 1000.0, "g": 1000.0, "pc": 1.0}.get(self.size_unit[pid], 1.0)
        return float(self.price[pid] / base * per)        # per litre / per kg / per piece

    # ---- vocabulary for instant suggestions (real catalogue strings, shown client-side) -------------
    def vocab(self) -> dict:
        if self._vocab is None:
            types = sorted(set(self.type))
            brands = sorted(set(self.brand))
            titles = sorted(set(self.title[~self.hidden]))
            self._vocab = {"types": types, "brands": brands, "titles": titles,
                           "categories": [{"key": c, "display": self.cat_display[c]} for c in CATEGORY_ORDER]}
        return self._vocab

    # ---- cart ---------------------------------------------------------------------------------------
    def set_qty(self, s: Session, pid: int, qty: int) -> None:
        pid, qty = int(pid), max(0, min(int(qty), 20))
        if not 0 <= pid < len(self.title):
            raise ValueError("unknown product")
        if qty and not self.qty[s.store, pid] > 0 and s.cart.get(pid, 0) < qty:
            raise ValueError("out of stock at this store")
        qty = min(qty, max(int(self.qty[s.store, pid]), s.cart.get(pid, 0)))   # cannot exceed store stock
        if qty:
            s.cart[pid] = qty
        else:
            s.cart.pop(pid, None)

    def cart_view(self, s: Session) -> dict:
        items, subtotal, count = [], 0.0, 0
        stock = self.in_stock(s.store)
        for pid, q in s.cart.items():
            c = self.card(pid, s.store, q)
            c["qty"] = q
            c["line_total"] = round(c["price"] * q, 2)
            c["available"] = bool(stock[pid])
            if c["available"]:
                subtotal += c["line_total"]
                count += q
            else:
                subs = self.eng.substitutes(pid, stock, 1)
                c["swap"] = self.card(subs[0], s.store) if len(subs) else None
            items.append(c)
        fee = 0.0 if subtotal == 0 or subtotal >= FREE_DELIVERY_FROM else DELIVERY_FEE
        return {"items": items, "count": count, "subtotal": round(subtotal, 2), "delivery_fee": fee,
                "free_delivery_from": FREE_DELIVERY_FROM, "to_free": round(max(0.0, FREE_DELIVERY_FROM - subtotal), 2),
                "total": round(subtotal + fee, 2), "unavailable": sum(1 for i in items if not i["available"])}

    def swap(self, s: Session, pid: int) -> None:
        stock = self.in_stock(s.store)
        subs = self.eng.substitutes(int(pid), stock, 1)
        q = s.cart.pop(int(pid), 0)
        if len(subs) and q:
            new = int(subs[0])
            s.cart[new] = min(s.cart.get(new, 0) + q, int(self.qty[s.store, new]))

    def place_demo_order(self, s: Session) -> dict:
        cv = self.cart_view(s)
        if not cv["count"]:
            raise ValueError("cart is empty")
        order = {"id": f"QR-DEMO-{random.randint(100000, 999999)}", "store": self.stores[s.store],
                 "items": [i for i in cv["items"] if i["available"]], "subtotal": cv["subtotal"],
                 "delivery_fee": cv["delivery_fee"], "total": cv["total"]}
        s.order = order
        s.cart = {pid: q for pid, q in s.cart.items() if not self.qty[s.store, pid] > 0}  # unavailable items stay
        return order

    # ---- pages --------------------------------------------------------------------------------------
    def home(self, s: Session) -> dict:
        stock = self.in_stock(s.store)
        veg_only = bool(self.personas.get(s.persona, {}).get("veg"))
        if veg_only:                                          # a vegetarian shopper's shelves show veg products only
            stock = stock & self.veg
        order = np.argsort(-self.buys, kind="stable")
        best = [int(i) for i in order if stock[i]][:12]
        sections = [{"id": "bestsellers", "title": f"Bestsellers at {self.stores[s.store].split(',')[0]}",
                     "note": "most bought in the simulated order logs, in stock here",
                     "products": self.cards(best, s)}]
        picked = [i for i in self.picked_for_you(s) if self.veg[i] or not veg_only]
        if picked:
            sections.append({"id": "for_you", "title": f"Picked for you · {self.personas[s.persona]['label']}",
                             "note": "ranked by the personalised LambdaMART from this demo shopper's simulated history",
                             "products": self.cards(picked, s)})
        cheap = [int(i) for i in order if stock[i] and self.price[i] <= 49][:12]
        sections.append({"id": "budget", "title": "Budget picks under ₹49", "note": "simulated prices, in stock here",
                         "products": self.cards(cheap, s)})
        for c in CATEGORY_ORDER:
            ids = [int(i) for i in order if stock[i] and self.cat[i] == c][:10]
            if not ids:                                       # e.g. Meat, Fish & Eggs for a vegetarian shopper
                continue
            sections.append({"id": f"cat_{c}", "title": self.cat_display[c], "category": c,
                             "products": self.cards(ids, s)})
        in_stock = self.in_stock(s.store)                     # category tiles count everything in stock
        counts = {c: int(((self.cat == c) & in_stock).sum()) for c in CATEGORY_ORDER}
        return {"page": "home", "sections": sections, "category_counts": counts}

    def picked_for_you(self, s: Session, k: int = 12) -> list[int]:
        user = self.user(s)
        if user is None:
            return []
        stats = self.eng.stats
        top_types = np.argsort(-stats.u_type_buy[user], kind="stable")[:4]
        types = self.b.retrieval["types"]
        stock = self.in_stock(s.store)
        out, seen = [], set()
        for t in top_types:
            if stats.u_type_buy[user][t] <= 0:
                continue
            r = self.eng.search(types[int(t)], user, stock, 6, "ltr", "filter", None)
            for i in r.ids:
                if int(i) not in seen and stock[i]:
                    seen.add(int(i))
                    out.append(int(i))
        return out[:k]

    def category(self, s: Session, key: str, sort: str = "relevance", filters: dict | None = None) -> dict:
        if key not in self.cat_display:
            raise ValueError("unknown category")
        stock = self.in_stock(s.store)
        ids = np.flatnonzero((self.cat == key) & ~self.hidden)
        ids = ids[np.argsort(-self.buys[ids], kind="stable")]
        ids = self._filter(ids, filters or {}, stock)
        ids = self._sort(ids, sort, stock)
        types = sorted(set(self.type[np.flatnonzero(self.cat == key)]))
        return {"page": "category", "category": key, "title": self.cat_display[key], "sort": sort,
                "filters": filters or {}, "types": types, "brands": sorted(set(self.brand[self.cat == key])),
                "products": self.cards(ids, s), "total": int(len(ids)), "in_stock": int(stock[ids].sum())}

    def product(self, s: Session, pid: int) -> dict:
        pid = int(pid)
        if self.hidden[pid]:
            raise ValueError("this product is not listed in the demo")
        stock = self.in_stock(s.store)
        same = np.flatnonzero(self.type_id == self.type_id[pid])
        same = [int(i) for i in same[np.argsort(-self.buys[same], kind="stable")] if i != pid and stock[i]][:10]
        subs = [] if stock[pid] else [int(i) for i in self.eng.substitutes(pid, stock, 6)]
        other = [{"store": self.stores[st], "id": st, "left": int(self.qty[st, pid])}
                 for st in self.stores if st != s.store and self.qty[st, pid] > 0][:5]
        return {"page": "product", "product": self.card(pid, s.store, s.cart.get(pid, 0)),
                "unit_price": round(self.unit_price(pid), 2),
                "unit": {"ml": "litre", "g": "kg"}.get(self.size_unit[pid], "piece"),
                "similar": self.cards(same, s), "substitutes": self.cards(subs, s), "other_stores": other}

    def search(self, s: Session, q: str, sort: str = "relevance", filters: dict | None = None,
               amazon: bool = True) -> dict:
        q = re.sub(r"\s+", " ", q or "").strip()[:100]
        if not q:
            return {"page": "search", "query": "", "products": [], "unavailable": [], "amazon": None}
        stock = self.in_stock(s.store)
        # "demote" ranks in-stock items exactly as the shipped "filter" policy does and also reports the best
        # out-of-stock matches; the grid keeps only in-stock items, the rest go to "not available here".
        r = self.eng.search(q, self.user(s), stock, 60, "ltr", "demote", None)
        pq = r.parsed
        ids = np.asarray(r.ids, int)
        ids = ids[stock[ids]] if len(ids) else ids
        rank = {int(i): n for n, i in enumerate(ids)}
        flt = filters or {}
        ids = self._filter(ids, flt, stock)
        # Sorting by price would pull the weak tail matches (mango, ketchup... for "onion") to the top. When the
        # top results agree on one product type, price sorts stay within that type and say how many are left out.
        scope = None
        if sort != "relevance" and len(ids):
            top = [self.type_id[i] for i in ids[:10]]
            focus = max(set(top), key=top.count)
            if top.count(focus) >= 6:
                keep = self.type_id[ids] == focus
                scope = {"type": self.type[ids[keep][0]], "left_out": int((~keep).sum())}
                ids = ids[keep]
        ids = self._sort(ids, sort, stock, rank)
        shown = {int(i) for i in ids}
        unavailable = []
        for pid in [int(i) for i in r.unavailable_exact if int(i) not in shown and not self.hidden[int(i)]][:3]:
            unavailable.append({"product": self.card(pid, s.store, s.cart.get(pid, 0)),
                                "substitutes": self.cards(self.eng.substitutes(pid, stock, 3), s)})
        cats = self.b.retrieval["categories"]
        interp = {"query": q, "rewritten": pq.rewritten, "corrections": dict(pq.corrections),
                  "size": f"{pq.size.value:g} {pq.size.unit}" if pq.size is not None else None,
                  "category": self.cat_display.get(cats[pq.category_id]) if pq.category_id is not None else None}
        interp["changed"] = bool(interp["corrections"]) or pq.rewritten.lower() != q.lower()
        base = [int(i) for i in np.asarray(r.ids, int) if not self.hidden[int(i)]]
        out = {"page": "search", "query": q, "interpretation": interp, "sort": sort, "filters": flt,
               "products": self.cards(ids, s), "unavailable": unavailable, "sort_scope": scope,
               "facets": {"categories": sorted({self.cat_display[self.cat[i]] for i in base}),
                          "brands": sorted({self.brand[i] for i in base})},
               "engine": {"name": "dark store · hybrid retrieval + click-debiased LambdaMART",
                          "candidates": int(r.n_candidates), "ms": round(r.timings_ms.get("total", 0), 1)}}
        if q.lower() not in [x.lower() for x in s.recent]:
            s.recent.insert(0, q)
            del s.recent[8:]
        out["amazon"] = self.amazon(q, 12) if amazon and self.catalog is not None else None
        return out

    def amazon(self, q: str, k: int = 12) -> dict:
        r = self.catalog.search(q, k=k)
        return {"total_products": int(self.catalog.size), "candidates": r["n_candidates"],
                "ms": round(r["timings_ms"]["total"], 1), "model": r["model"],
                "results": [{"title": h["title"], "brand": h["brand"], "color": h["color"], "asin": h["product_id"],
                             "score": round(h["score"], 3), "found_by": h["retrieved_by"]} for h in r["results"]]}

    # ---- filtering and sorting ------------------------------------------------------------------------
    def _filter(self, ids, f: dict, stock) -> np.ndarray:
        ids = np.asarray(ids, int)
        if f.get("in_stock"):
            ids = ids[stock[ids]]
        if f.get("veg"):
            ids = ids[self.veg[ids]]
        if f.get("brand"):
            ids = ids[self.brand[ids] == f["brand"]]
        if f.get("category"):
            ids = ids[np.array([self.cat_display[self.cat[i]] == f["category"] for i in ids], bool)] if len(ids) else ids
        if f.get("type"):
            ids = ids[self.type[ids] == f["type"]]
        if f.get("max_price"):
            ids = ids[self.price[ids] <= float(f["max_price"])]
        return ids

    def _sort(self, ids, sort: str, stock, rank: dict | None = None) -> np.ndarray:
        ids = np.asarray(ids, int)
        if sort not in SORTS:
            raise ValueError("unknown sort")
        if sort == "relevance":
            key = [(not stock[i], rank.get(int(i), 0) if rank else 0) for i in ids]
        elif sort == "price_asc":
            key = [(not stock[i], self.price[i]) for i in ids]
        elif sort == "price_desc":
            key = [(not stock[i], -self.price[i]) for i in ids]
        else:
            key = [(not stock[i], self.unit_price(int(i))) for i in ids]
        return ids[sorted(range(len(ids)), key=lambda j: key[j])] if len(ids) else ids


def mispriced(products) -> np.ndarray:
    """Products whose simulated price fails the catalogue checks at error level (quickrank/data/catalog_checks.py).

    Release artifacts-v2 was built before the simulator's pack-pricing units bug was fixed: it compared
    grams with pieces, so "Apple 1 kg" cost Rs 11,636-27,267 and "Mango 6 pc" / "Soap 4 pc" Rs 1-4 (80 SKUs).
    The storefront hides such products rather than invent a price; a release built with the fixed
    simulator has none, so nothing is hidden there."""
    from quickrank.data.catalog_checks import validate_catalog
    bad = {i["product_id"] for i in validate_catalog(products) if i["severity"] == "error" and i["check"] != "veg_flag"}
    ids = products.product_id.to_numpy() if "product_id" in products else np.arange(len(products))
    return np.isin(ids, list(bad))


# ---- loading the release ------------------------------------------------------------------------------
def load_metrics(d: Path) -> dict:
    """Headline numbers for 'How QuickRank works', read from the release's own evaluation reports."""
    def j(p):
        return json.loads((d / p).read_text())
    rank, retr = j("esci/ranking_report.json"), j("esci/retrieval_report.json")
    serv, sim = j("catalog/serving_report.json"), j("quickcommerce/eval_report.json")
    pipe = j("quickcommerce/pipeline_report.json")
    e2e = serv["end_to_end"]
    return {"esci_lgbm": rank["test"]["lgbm_lambdamart_all_features"]["ndcg"]["mean"],
            "esci_bm25": rank["test"]["bm25_title"]["ndcg"]["mean"], "esci_test_queries": rank["data"]["queries"]["test"],
            "e2e_rerank": e2e["retrieval_plus_lgbm_rerank"]["ndcg@10"]["mean"],
            "e2e_retrieval": e2e["retrieval_only_rrf"]["ndcg@10"]["mean"], "e2e_queries": e2e["n_queries"],
            "recall_hybrid": retr["systems"]["hybrid_rrf_bm25_dense"]["recall@100"]["mean"],
            "recall_bm25": retr["systems"]["bm25"]["recall@100"]["mean"],
            "sim_quickrank": sim["systems"]["quickrank"]["ndcg"]["mean"],
            "sim_v0": sim["systems"]["v0_production"]["ndcg"]["mean"],
            "sim_v0_oos": sim["systems"]["v0_production"]["oos10"]["mean"], "sim_sessions": sim["n_sessions"],
            "catalog_size": serv["corpus_size"], "nprobe": serv["nprobe"], "world": pipe["world"]}


def load_shop(data: Path, catalog=None) -> Shop:
    """Build the shop from an extracted, verified `artifacts-v2` release directory."""
    from quickrank.artifacts import load_bundle
    from quickrank.serving.app import _personas
    from quickrank.storage import db
    b = load_bundle(str(data / "quickcommerce"))
    conn = db.connect(str(data / "quickcommerce" / "quickrank.db"))
    try:
        qty, _ = db.read_inventory(conn, b.n_stores, len(b.products))
        rows = list(conn.execute("SELECT store_id, name, city FROM stores ORDER BY store_id"))
    finally:
        conn.close()
    shop = Shop(b, qty, {int(i): f"{n}, {c}" for i, n, c in rows}, _personas(b), catalog)
    shop.metrics = load_metrics(data)
    return shop
