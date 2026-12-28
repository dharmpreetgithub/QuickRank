"""Consistency checks for a (simulated) product catalogue's sizes and prices.

    issues = validate_catalog(products)      # products: DataFrame with the simulator's columns

Each issue is a dict {product_id, title, type_key, check, severity, detail}. Severity "error" means the
price cannot be right (a unit mix-up, a pack priced below a smaller pack of the same product, a unit
price far outside its type); "warn" means it is implausible for an Indian quick-commerce shelf but not
provably wrong. scripts/validate_catalog.py runs these over a release or a freshly built world.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from quickrank.data.catalog_spec import CATALOG_SPEC, PIECE_SIZE
from quickrank.data.pricing import UnitMismatch, measure
from quickrank.text.normalize import Size

PRICE_MIN = 5.0          # Rs; nothing on a grocery shelf is cheaper
PRICE_MAX = 2000.0       # Rs; the dearest legitimate packs (60 diapers, 1 l A2 ghee) are Rs 1,000-1,800
UNIT_PRICE_SPREAD = 3.0  # unit price within 1/3x .. 3x of the type's reference (brand premium x variant spread)
PACK_SLACK = 1.05        # a bigger pack may not cost more per unit than a smaller one (5% for rounding)


_first_size = {spec[0]: Size.of(*spec[3][0]) for specs in CATALOG_SPEC.values() for spec in specs}


def _issue(row, check: str, severity: str, detail: str) -> dict:
    return {"product_id": int(row.product_id), "title": row.title, "type_key": row.type_key,
            "check": check, "severity": severity, "detail": detail}


def comparable_measure(row, piece_sizes: dict = PIECE_SIZE) -> Size:
    piece = Size.of(*piece_sizes[row.type_key]) if row.type_key in piece_sizes else None
    return measure(Size(float(row.size_base), row.size_unit), piece)


# A guard against one known inconsistency (a veg type with a non-veg variant), not a classifier: it can only
# withdraw a veg flag, never grant one. "egg-free" / "without egg" don't count as naming egg.
NON_VEG_WORDS = re.compile(r"(?<!no )(?<!without )\b(?:chicken|mutton|fish|egg|eggs|prawn|prawns|meat|keema|bacon|ham|"
                           r"pork|beef|tuna|salmon)\b(?![- ]?free)", re.I)


def veg_contradictions(products: pd.DataFrame) -> pd.Series:
    """Products flagged vegetarian whose title names meat, fish or egg (e.g. "Chicken Instant Noodles")."""
    return products.veg.astype(bool) & products.title.str.contains(NON_VEG_WORDS)


def validate_catalog(products: pd.DataFrame, piece_sizes: dict = PIECE_SIZE) -> list[dict]:
    issues: list[dict] = []
    p = products.reset_index(drop=True)
    if "product_id" not in p:
        p = p.assign(product_id=np.arange(len(p)))
    m = [comparable_measure(r, piece_sizes) for r in p.itertuples()]
    p = p.assign(m_value=[x.value for x in m], m_unit=[x.unit for x in m])
    p = p.assign(unit_price=p.price / p.m_value.where(p.m_value > 0))

    if "veg" in p and "title" in p:
        for r in p[veg_contradictions(p)].itertuples():
            issues.append(_issue(r, "veg_flag", "error", "marked vegetarian but the title names a non-veg item"))
    for r in p.itertuples():
        if r.size_unit not in ("g", "ml", "pc") or not r.size_base > 0:
            issues.append(_issue(r, "size", "error", f"unparseable size {r.size_text!r}"))
        if not np.isfinite(r.price) or r.price < PRICE_MIN:
            issues.append(_issue(r, "price_range", "error" if r.price < 1 else "warn",
                                 f"Rs {r.price:g} is below Rs {PRICE_MIN:g}"))
        elif r.price > PRICE_MAX:
            issues.append(_issue(r, "price_range", "warn", f"Rs {r.price:g} is above Rs {PRICE_MAX:g}"))

    for tkey, g in p.groupby("type_key"):
        units = set(g.m_unit)
        if len(units) > 1:          # pieces mixed with weight and no PIECE_SIZE to convert them
            for r in g.itertuples():
                issues.append(_issue(r, "mixed_units", "error",
                                     f"type mixes {sorted(units)} without a piece size; prices cannot be compared"))
            continue
        # Reference unit price: the packs of the size the spec prices directly (its first listed size),
        # so a broken size can't drag the reference with it; else the type's median.
        first = _first_size.get(tkey)
        ref = g[(g.size_base == first.value) & (g.size_unit == first.unit)] if first else g.iloc[0:0]
        med = (ref if len(ref) else g).unit_price.median()
        for r in g.itertuples():
            ratio = r.unit_price / med
            if not 1 / UNIT_PRICE_SPREAD <= ratio <= UNIT_PRICE_SPREAD:
                issues.append(_issue(r, "unit_price_outlier", "error",
                                     f"Rs {r.unit_price:.3g}/{r.m_unit} is {ratio:.2g}x the {tkey} median"))
        # within one brand + variant, a bigger pack costs more in total and no more per unit
        for _, gv in g.groupby(["brand", "variant"]):
            gv = gv.sort_values("m_value")
            rows = list(gv.itertuples())
            for small, big in zip(rows, rows[1:]):
                if big.m_value <= small.m_value:
                    continue
                if big.price < small.price:
                    issues.append(_issue(big, "pack_order", "error",
                                         f"{big.size_text} costs less than {small.size_text}"
                                         f" (Rs {big.price:g} < {small.price:g})"))
                elif big.unit_price > small.unit_price * PACK_SLACK:
                    issues.append(_issue(big, "pack_unit_price", "error",
                                         f"{big.size_text} costs more per {big.m_unit} than {small.size_text}"))
    return issues


def check_spec(spec: dict, piece_sizes: dict = PIECE_SIZE) -> list[str]:
    """Spec-level problems: types whose sizes can't be priced against each other."""
    from quickrank.data.pricing import pack_ratio
    problems = []
    for specs in spec.values():
        for tkey, _disp, _variants, sizes, *_ in specs:
            piece = Size.of(*piece_sizes[tkey]) if tkey in piece_sizes else None
            first = Size.of(*sizes[0])
            for s in sizes:
                try:
                    pack_ratio(Size.of(*s), first, piece)
                except UnitMismatch as e:
                    problems.append(f"{tkey}: {e}")
    return problems
