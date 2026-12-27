"""Seeded quick-commerce world simulator.

Generates everything a search team would have access to, plus the hidden
ground truth they would *not* have:

  observable                    hidden (used only for labels / click simulation)
  ----------                    -------------------------------------------------
  catalog (titles, attributes)  product quality
  dark stores + daily stock     each user's favourite brand per category
  users (id, home store)        each user's vegetarian constraint
  search sessions (query text)  the structured intent behind each query

The click model is position-based (examination x attractiveness), which is the
standard assumption behind unbiased learning-to-rank. Examination probability
at rank k is (1/k)^ETA. Attractiveness depends only on the hidden session gain.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quickrank.data.catalog_checks import NON_VEG_WORDS as _NON_VEG
from quickrank.data.catalog_spec import (
    BRAND_SUFFIXES,
    BRAND_SYLLABLES,
    CATALOG_SPEC,
    CATEGORY_DISPLAY,
    CATEGORY_QUERIES,
    PIECE_SIZE,
)
from quickrank.data.pricing import pack_price
from quickrank.text.normalize import Size

ETA = 1.0                      # position-bias severity
MAX_SHOWN = 20                 # results rendered per search page
ATTRACT = np.array([0.03, 0.12, 0.35, 0.65, 0.90])   # P(click | examined, gain)
PURCHASE = np.array([0.0, 0.03, 0.15, 0.45, 0.65])   # P(buy | click, gain)

# How users phrase a query. Weights sum to 1.
QUERY_FORMS = {
    "type": 0.27, "alias_seen": 0.12, "alias_unseen": 0.08, "brand_type": 0.13,
    "variant_type": 0.12, "size_type": 0.08, "typo": 0.10, "brand_only": 0.04, "category": 0.06,
}

# Everyday demand skew across product types (others default to 1.0).
TYPE_DEMAND = {"milk": 6, "bread": 4, "eggs": 4, "curd": 3, "onion": 3, "tomato": 3, "potato": 3, "chips": 3,
               "atta": 2.5, "soft_drink": 2.5, "biscuits": 2.5, "paneer": 2, "banana": 2, "noodles": 2,
               "rice": 2, "butter": 2, "chocolate": 2, "ice_cream": 2, "chicken": 2, "tea": 1.5, "water": 1.5}


def _rng(*keys) -> np.random.Generator:
    h = hashlib.blake2b("|".join(map(str, keys)).encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(h, "little"))


def _typo(word: str, rng: np.random.Generator) -> str:
    if len(word) < 4:
        return word + word[-1]
    i = int(rng.integers(1, len(word) - 1))
    op = rng.integers(4)
    if op == 0:   # deletion
        return word[:i] + word[i + 1:]
    if op == 1:   # transposition
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == 2:   # duplication
        return word[:i] + word[i] + word[i:]
    keyboard = "qwertyuiopasdfghjklzxcvbnm"
    return word[:i] + keyboard[int(rng.integers(26))] + word[i + 1:]


@dataclass
class World:
    products: pd.DataFrame
    stores: pd.DataFrame
    users: pd.DataFrame
    assortment: np.ndarray           # bool [n_stores, n_products]
    oos_rate: np.ndarray             # float [n_products] daily stock-out hazard
    user_fav_brand: np.ndarray       # int [n_users, n_categories] -> brand id (hidden)
    brands: list[str]
    categories: list[str]
    types: list[str]
    type_meta: dict = field(default_factory=dict)
    seed: int = 7

    # ------------------------------------------------------------------ stock
    def in_stock(self, day: int, store: int) -> np.ndarray:
        """Deterministic stock snapshot for (day, store)."""
        r = _rng(self.seed, "stock", day, store).random(len(self.products))
        return self.assortment[store] & (r > self.oos_rate)

    # ------------------------------------------------------------- relevance
    def relevance(self, intent: dict) -> np.ndarray:
        """Graded query-product relevance 0..3 from the hidden intent."""
        p = self._arr
        form = intent["form"]
        if form == "category":
            return np.where(p["cat"] == intent["cat_id"], 3, 0).astype(np.int8)
        if form == "brand_only":
            return np.where(p["brand"] == intent["brand_id"], 3, 0).astype(np.int8)
        type_match = p["type"] == intent["type_id"]
        rel = np.where(type_match, 3, np.where(p["cat"] == intent["cat_id"], 1, 0)).astype(np.int8)
        mismatch = np.zeros(len(rel), dtype=bool)
        if intent.get("brand_id") is not None:
            mismatch |= p["brand"] != intent["brand_id"]
        if intent.get("variant"):
            mismatch |= p["variant"] != intent["variant"]
        if intent.get("size_base") is not None:
            mismatch |= p["size_base"] != intent["size_base"]
        rel[type_match & mismatch] = 2
        return rel

    def session_gain(self, intent: dict, user: int, stock: np.ndarray) -> np.ndarray:
        """What the shopper actually values: relevant, buyable now, fits their constraints, favourite brand."""
        p = self._arr
        rel = self.relevance(intent).astype(np.int8)
        fav = self.user_fav_brand[user][p["cat"]] == p["brand"]
        gain = rel + ((rel >= 2) & fav).astype(np.int8)
        if self.users.vegetarian.values[user]:
            gain[~p["veg"]] = 0
        gain[~stock] = 0
        return gain

    @property
    def _arr(self) -> dict:
        if not hasattr(self, "_cache"):
            df = self.products
            self._cache = {
                "cat": df.cat_id.values, "type": df.type_id.values, "brand": df.brand_id.values,
                "variant": df.variant.values, "size_base": df.size_base.values, "veg": df.veg.values,
            }
        return self._cache


# ---------------------------------------------------------------------------
def build_world(seed: int = 7, n_stores: int = 24, n_users: int = 4000) -> World:
    rng = np.random.default_rng(seed)
    categories = list(CATALOG_SPEC)
    # ---- brands: a pool per category, minted from syllables, globally unique
    combos = [a + b for a in BRAND_SYLLABLES for b in BRAND_SUFFIXES]
    rng.shuffle(combos)
    brands: list[str] = []
    cat_brands: dict[str, list[int]] = {}
    for c in categories:
        ids = []
        for _ in range(16):
            ids.append(len(brands))
            brands.append(combos[len(brands)])
        cat_brands[c] = ids
    # Zipfian brand popularity within a category
    brand_pop = np.zeros(len(brands))
    for ids in cat_brands.values():
        w = 1.0 / np.arange(1, len(ids) + 1) ** 0.9
        brand_pop[ids] = w / w.max()
    brand_premium = rng.lognormal(0.0, 0.18, len(brands))

    rows = []
    types: list[str] = []
    type_meta = {}
    for ci, c in enumerate(categories):
        for (tkey, disp, variants, sizes, base_price, veg, al_seen, al_unseen) in CATALOG_SPEC[c]:
            ti = len(types)
            types.append(tkey)
            type_meta[tkey] = dict(display=disp, cat=c, variants=variants, sizes=sizes, veg=veg,
                                   aliases_seen=al_seen, aliases_unseen=al_unseen)
            n_b = int(rng.integers(8, 15))
            # popular brands are more likely to be present in a type
            pool = np.array(cat_brands[c])
            pb = brand_pop[pool] + 0.15
            chosen = rng.choice(pool, size=n_b, replace=False, p=pb / pb.sum())
            for b in chosen:
                for v in variants:
                    vf = rng.uniform(0.9, 1.3)
                    for (sv, su) in sizes:
                        if rng.random() > 0.8:
                            continue
                        first = Size.of(*sizes[0])
                        this = Size.of(sv, su)
                        piece = Size.of(*PIECE_SIZE[tkey]) if tkey in PIECE_SIZE else None
                        price = pack_price(base_price, this, first, piece, brand_premium[b], vf)
                        quality = rng.beta(2.5, 2.0)
                        rows.append(dict(
                            title=f"{brands[b]} {v} {disp} {sv:g} {su}",
                            brand=brands[b], brand_id=int(b), type_key=tkey, type_id=ti, type_display=disp,
                            category=c, cat_id=ci, category_display=CATEGORY_DISPLAY[c],
                            variant=v, size_text=f"{sv:g} {su}", size_base=this.value, size_unit=this.unit,
                            price=round(float(price), 0), veg=bool(veg) and not _NON_VEG.search(v),
                            quality=float(quality),
                            popularity_prior=float(brand_pop[b] * (0.5 + quality)),
                        ))
    products = pd.DataFrame(rows)
    products.insert(0, "product_id", np.arange(len(products)))
    n_p = len(products)

    # ---- dark stores and assortment: popular SKUs are carried more widely
    cities = ["Delhi NCR", "Bengaluru", "Mumbai"]
    stores = pd.DataFrame({"store_id": np.arange(n_stores),
                           "city": [cities[i % 3] for i in range(n_stores)],
                           "name": [f"DS-{cities[i % 3].split()[0][:3].upper()}-{i:02d}" for i in range(n_stores)]})
    pop_pct = products.popularity_prior.rank(pct=True).values
    p_carry = 0.45 + 0.5 * pop_pct
    assortment = rng.random((n_stores, n_p)) < p_carry
    oos_rate = 0.04 + 0.12 * pop_pct * rng.uniform(0.5, 1.5, n_p)  # popular items sell out more

    # ---- users with hidden preferences
    users = pd.DataFrame({"user_id": np.arange(n_users),
                          "home_store": rng.integers(0, n_stores, n_users),
                          "vegetarian": rng.random(n_users) < 0.35,
                          "activity": rng.lognormal(0, 0.8, n_users)})
    fav = np.zeros((n_users, len(categories)), dtype=np.int64)
    for ci, c in enumerate(categories):
        ids = np.array(cat_brands[c])
        w = brand_pop[ids] ** 0.7
        fav[:, ci] = rng.choice(ids, size=n_users, p=w / w.sum())
    return World(products=products, stores=stores, users=users, assortment=assortment, oos_rate=oos_rate,
                 user_fav_brand=fav, brands=brands, categories=categories, types=types, type_meta=type_meta,
                 seed=seed)


# ---------------------------------------------------------------------------
def _size_phrase(sv: float, su: str, rng) -> str:
    unit_forms = {"l": ["l", "litre", "ltr"], "ml": ["ml"], "kg": ["kg", "kgs"], "g": ["g", "gm", "gms"],
                  "pc": ["pcs", "pc", "pieces"]}
    u = unit_forms[su][int(rng.integers(len(unit_forms[su])))]
    return f"{sv:g}{u}" if rng.random() < 0.5 else f"{sv:g} {u}"


def sample_intent(world: World, user: int, rng: np.random.Generator) -> tuple[str, dict]:
    """Draw (query_text, hidden_intent) for one search."""
    veg = bool(world.users.vegetarian.values[user])
    forms = list(QUERY_FORMS)
    form = forms[rng.choice(len(forms), p=np.array(list(QUERY_FORMS.values())))]
    cats = world.categories
    if form == "category":
        ci = int(rng.integers(len(cats)))
        if veg and cats[ci] == "meat_eggs":
            ci = cats.index("snacks")
        qs = CATEGORY_QUERIES[cats[ci]]
        return qs[int(rng.integers(len(qs)))], {"form": form, "cat_id": ci}

    types = [t for t in world.types if not (veg and not world.type_meta[t]["veg"])]
    w = np.array([TYPE_DEMAND.get(t, 1.0) for t in types])
    tkey = types[rng.choice(len(types), p=w / w.sum())]
    meta = world.type_meta[tkey]
    ti = world.types.index(tkey)
    ci = cats.index(meta["cat"])
    intent = {"form": form, "type_id": ti, "cat_id": ci, "brand_id": None, "variant": None, "size_base": None}
    disp = meta["display"].lower()
    sku = world.products[world.products.type_id == ti]

    if form == "brand_only":
        # the user's favourite brand in this category, if it sells this type, else any brand of the type
        fav = int(world.user_fav_brand[user, ci])
        b = fav if (sku.brand_id == fav).any() else int(sku.brand_id.values[rng.integers(len(sku))])
        return world.brands[b].lower(), {"form": form, "brand_id": b, "cat_id": ci}
    if form == "alias_seen" and meta["aliases_seen"]:
        return meta["aliases_seen"][int(rng.integers(len(meta["aliases_seen"])))], intent
    if form == "alias_unseen" and meta["aliases_unseen"]:
        return meta["aliases_unseen"][int(rng.integers(len(meta["aliases_unseen"])))], intent
    if form == "brand_type":
        fav = int(world.user_fav_brand[user, ci])
        if rng.random() < 0.7 and (sku.brand_id == fav).any():
            b = fav
        else:
            b = int(sku.brand_id.values[rng.integers(len(sku))])
        intent["brand_id"] = b
        return f"{world.brands[b].lower()} {disp}", intent
    if form == "variant_type" and len(meta["variants"]) > 1:
        v = meta["variants"][int(rng.integers(len(meta["variants"])))]
        intent["variant"] = v
        return f"{v.lower()} {disp}", intent
    if form == "size_type" and len(meta["sizes"]) > 1:
        sv, su = meta["sizes"][int(rng.integers(len(meta["sizes"])))]
        intent["size_base"] = Size.of(sv, su).value
        sp = _size_phrase(sv, su, rng)
        return (f"{disp} {sp}" if rng.random() < 0.7 else f"{sp} {disp}"), intent
    if form == "typo":
        words = disp.split()
        j = int(np.argmax([len(x) for x in words]))
        words[j] = _typo(words[j], rng)
        return " ".join(words), intent
    intent["form"] = "type"
    return disp, intent


def generate_sessions(world: World, n_days: int = 30, sessions_per_day: int = 2800, random_frac: float = 0.05,
                      seed: int = 11) -> pd.DataFrame:
    """Search sessions with hidden intents. Users search from their home dark store."""
    rng = np.random.default_rng(seed)
    act = world.users.activity.values
    rows = []
    sid = 0
    for day in range(n_days):
        us = rng.choice(len(act), size=sessions_per_day, p=act / act.sum())
        for u in us:
            q, intent = sample_intent(world, int(u), rng)
            rows.append(dict(session_id=sid, day=day, user_id=int(u), store_id=int(world.users.home_store.values[u]),
                             query=q, randomized=bool(rng.random() < random_frac), **{f"i_{k}": v for k, v in intent.items()}))
            sid += 1
    return pd.DataFrame(rows)


def intent_of(row) -> dict:
    """Rebuild the hidden intent dict from a session row."""
    d = {}
    for k in ("form", "type_id", "cat_id", "brand_id", "variant", "size_base"):
        v = row.get(f"i_{k}") if isinstance(row, dict) else getattr(row, f"i_{k}", None)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            d[k] = int(v) if k in ("type_id", "cat_id", "brand_id") else v
        else:
            d[k] = None
    return d


def simulate_clicks(gain_at_rank: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Position-based click model + purchase after click. Input: gains of the shown list in rank order."""
    k = np.arange(1, len(gain_at_rank) + 1)
    examine = rng.random(len(k)) < (1.0 / k) ** ETA
    g = np.clip(gain_at_rank, 0, 4)
    click = examine & (rng.random(len(k)) < ATTRACT[g])
    buy = click & (rng.random(len(k)) < PURCHASE[g])
    return click, buy
