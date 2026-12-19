"""The ESCI adapter runs end-to-end on a tiny fixture in the official column layout (CSV variant)."""
import pandas as pd

from quickrank.data.esci import evaluate, load


def test_esci_adapter_on_fixture(tmp_path):
    rows, prods = [], []
    pid = 0
    for qid, (q, good, bad) in enumerate([("usb c charger", "USB C Fast Charger 30W", "Garden Hose 50ft"),
                                          ("running shoes men", "Men Running Shoes Lightweight", "Coffee Mug"),
                                          ("wireless mouse", "Wireless Optical Mouse", "Yoga Mat Thick")]):
        for title, label in [(good, "E"), (bad, "I"), (title_s := good + " Case", "C")]:
            prods.append({"product_id": f"P{pid}", "product_title": title, "product_brand": "Acme",
                          "product_locale": "us"})
            rows.append({"query_id": qid, "query": q, "product_id": f"P{pid}", "product_locale": "us",
                         "esci_label": label, "small_version": 1, "large_version": 1, "split": "test"})
            pid += 1
    pd.DataFrame(rows).to_csv(tmp_path / "shopping_queries_dataset_examples.csv", index=False)
    pd.DataFrame(prods).to_csv(tmp_path / "shopping_queries_dataset_products.csv", index=False)
    ex = load(tmp_path)
    assert len(ex) == 9 and set(ex.gain) == {0, 1, 3}
    rep = evaluate(ex, dim=4)
    assert rep["n_queries"] == 3
    assert rep["bm25"]["ndcg@10"] > rep["random"]["ndcg@10"] - 1e-9
