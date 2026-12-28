import pytest

from quickrank.data.simulator import build_world
from quickrank.text.normalize import Size, extract_size, normalize, tokenize
from quickrank.text.query_understanding import QueryUnderstanding
from quickrank.text.spell import SpellCorrector, damerau_levenshtein


def test_normalize_units_and_punctuation():
    assert normalize("Amul Milk, 500ML!") == "amul milk 500 ml"
    assert normalize("1 Litre") == "1 l"
    assert normalize("2kgs") == "2 kg"
    assert normalize("Cream & Onion") == "cream & onion"


def test_tokenize_light_stemming():
    assert tokenize("Eggs Biscuits glass") == ["egg", "biscuit", "glass"]


def test_extract_size_canonicalises_units():
    s, rest = extract_size(normalize("toned milk 1 litre"))
    assert s == Size.of(1000, "ml") and rest == "toned milk"
    s2, _ = extract_size(normalize("milk 1000ml"))
    assert s == s2
    assert extract_size("milk")[0] is None


@pytest.mark.parametrize("a,b,d", [("milk", "milk", 0), ("mlik", "milk", 1), ("doodh", "dudh", 2),
                                   ("paneer", "panner", 1), ("abc", "xyz", 3)])
def test_damerau_levenshtein(a, b, d):
    assert damerau_levenshtein(a, b, limit=3) == d


def test_spell_corrector_prefers_frequent_and_close():
    sc = SpellCorrector({"milk": 100, "silk": 2, "chips": 50, "doodh": 10})
    assert sc.correct("mlik") == "milk"
    assert sc.correct("chps") == "chips"
    assert sc.correct("dudh") == "dudh"       # 4-letter tokens get one edit at most: 2 edits away is left alone
    sc2 = SpellCorrector({"paneer": 5, "milk": 10})
    assert sc2.correct("panneer") == "paneer"
    assert sc.correct("zzzzzz") == "zzzzzz"     # nothing close -> unchanged
    assert sc.correct("500") == "500"


@pytest.fixture(scope="module")
def qu():
    w = build_world(seed=7, n_users=50)
    return QueryUnderstanding(w.products, w.categories), w


def test_hinglish_rewrite_and_category(qu):
    q, w = qu
    p = q.parse("doodh")
    assert p.rewritten == "milk" and p.type_hints == ["milk"]
    assert q.parse("hari mirch").rewritten == "green chilli"
    assert q.parse("sabzi").category_id == w.categories.index("fruits_vegetables")


def test_unseen_spelling_recovered_by_spell_then_lexicon(qu):
    q, _ = qu
    p = q.parse("pyaaz 1kg")          # 'pyaaz' is not in the lexicon; 'pyaz' is
    assert p.rewritten == "onion"
    assert p.size == Size.of(1, "kg")


def test_brand_detection(qu):
    q, w = qu
    brand = w.products.brand.iloc[0]
    p = q.parse(f"{brand.lower()} milk")
    assert w.products.brand_id.iloc[0] in p.brand_ids


def test_romanisation_variants_and_split_words():
    from quickrank.text.query_understanding import roman_variants
    v = roman_variants("dudh")
    assert "doodh" in v and v.index("doodh") < len(v)
    assert "jeera" in roman_variants("jira") and "besan" in roman_variants("baisan")
    assert roman_variants("ab", depth=1) == [x for x in roman_variants("ab", depth=1) if len(x) >= 2]


def test_romanisation_only_touches_unknown_words(artifacts):
    from quickrank.artifacts import load_bundle
    qu = load_bundle(str(artifacts)).engine.qu
    for q in ("milk", "bread", "atta 5kg", "paneer", "chips"):      # known words are never rewritten
        a = qu.parse(q).rewritten
        qu.romanize = False
        b = qu.parse(q).rewritten
        qu.romanize = True
        assert a == b, q
    assert "milk" in qu.parse("dudh").rewritten                     # doodh is a lexicon word for milk
    assert qu.parse("tooth paste").corrected == "toothpaste"
