"""Regression tests for pack pricing and the catalogue checks (the grams-vs-pieces bug of artifacts-v2)."""
import pandas as pd
import pytest

from quickrank.data.catalog_checks import check_spec, validate_catalog
from quickrank.data.catalog_spec import CATALOG_SPEC, PIECE_SIZE
from quickrank.data.pricing import PACK_EXPONENT, UnitMismatch, measure, pack_price, pack_ratio
from quickrank.data.simulator import build_world
from quickrank.text.normalize import Size

G, KG, ML, L, PC = (lambda v: Size.of(v, "g")), (lambda v: Size.of(v, "kg")), (lambda v: Size.of(v, "ml")), \
    (lambda v: Size.of(v, "l")), (lambda v: Size.of(v, "pc"))


def test_units_normalise_to_one_base():
    assert KG(1) == G(1000) and KG(2.5) == G(2500)
    assert L(1) == ML(1000) and L(1.5) == ML(1500)
    assert PC(6) == Size(6, "pc")


@pytest.mark.parametrize("big, small, ratio", [
    (G(500), G(100), 5), (KG(1), G(500), 2), (KG(2), KG(1), 2),          # grams and kilograms
    (L(1), ML(500), 2), (L(6), ML(500), 12),                             # litres and millilitres
    (PC(12), PC(6), 2), (PC(30), PC(6), 5),                              # pieces and packs
])
def test_same_measure_ratio(big, small, ratio):
    assert pack_ratio(big, small) == pytest.approx(ratio)


def test_mixed_units_need_a_piece_size():
    with pytest.raises(UnitMismatch):
        pack_ratio(KG(1), PC(4))                    # the artifacts-v2 bug: 1000 / 4 = 250
    with pytest.raises(UnitMismatch):
        pack_ratio(PC(6), KG(1))                    # and the reverse: 6 / 1000
    with pytest.raises(UnitMismatch):
        pack_ratio(L(1), G(500))                    # volume vs weight is never comparable
    apple = Size.of(*PIECE_SIZE["apple"])
    assert measure(PC(4), apple) == G(720)
    assert pack_ratio(KG(1), PC(4), apple) == pytest.approx(1000 / 720)
    assert pack_ratio(PC(6), KG(1), Size.of(*PIECE_SIZE["mango"])) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        measure(PC(4), PC(1))                        # a piece size must be a weight or volume


def test_pack_price_volume_discount_and_monotone():
    p100, p500 = pack_price(40, G(100), G(100)), pack_price(40, G(500), G(100))
    assert p100 == 40 and p500 == pytest.approx(40 * 5 ** PACK_EXPONENT)
    assert p500 > p100 and p500 / 500 < p100 / 100   # costs more, less per gram
    soap = Size.of(*PIECE_SIZE["soap"])
    assert 100 < pack_price(40, PC(4), G(100), soap) < 160   # 4 x 100 g bars, was Rs 1-4


def test_every_spec_type_is_priceable():
    assert check_spec(CATALOG_SPEC) == []
    mixed = {s[0] for specs in CATALOG_SPEC.values() for s in specs
             if len({Size.of(*z).unit for z in s[3]}) > 1}
    assert mixed == {"apple", "mango", "soap"} and mixed <= set(PIECE_SIZE)


def test_spec_without_piece_size_is_reported():
    bad = {"x": [("widget", "Widget", ["A"], [(4, "pc"), (1, "kg")], 100, True, [], [])]}
    assert any("widget" in p for p in check_spec(bad, piece_sizes={}))


def _toy(rows):
    cols = ["product_id", "title", "type_key", "brand", "variant", "size_text", "size_base", "size_unit", "price"]
    return pd.DataFrame(rows, columns=cols)


def test_checks_catch_each_failure():
    df = _toy([
        (0, "A Onion 500 g", "onion", "A", "Red", "500 g", 500, "g", 20),
        (1, "A Onion 1 kg", "onion", "A", "Red", "1 kg", 1000, "g", 15),       # bigger pack cheaper
        (2, "B Onion 500 g", "onion", "B", "Red", "500 g", 500, "g", 21),
        (3, "C Onion 500 g", "onion", "C", "Red", "500 g", 500, "g", 400),     # 20x unit price
        (4, "D Milk 1 l", "milk", "D", "Toned", "1 l", 1000, "ml", 2),         # below Rs 5
        (5, "E Widget 4 pc", "widget", "E", "A", "4 pc", 4, "pc", 100),
        (6, "E Widget 1 kg", "widget", "E", "A", "1 kg", 1000, "g", 200),     # mixed units, no piece size
    ])
    checks = {(i["product_id"], i["check"]) for i in validate_catalog(df)}
    assert (1, "pack_order") in checks and (3, "unit_price_outlier") in checks
    assert (4, "price_range") in checks and (5, "mixed_units") in checks and (6, "mixed_units") in checks
    assert not any(pid in (0, 2) for pid, _ in checks)


def test_fresh_simulator_catalogue_is_clean():
    products = build_world().products
    issues = validate_catalog(products)
    assert [i for i in issues if i["severity"] == "error"] == []
    apples = products[products.type_key == "apple"]
    assert apples.price.max() < 400                    # was up to Rs 27,267 for 1 kg
    assert products[products.type_key.isin(["mango", "soap"])].price.min() >= 20   # was Rs 1-4
