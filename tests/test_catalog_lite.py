"""The torch-free demo engine must return what the FastAPI CatalogEngine returns (same files, same code)."""
import json
import pickle
import zipfile

import faiss
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
import torch

from quickrank.models import featurizer, two_tower
from quickrank.models.two_tower import Featurizer, TwoTower, TwoTowerEncoder
from quickrank.retrieval.sparse_bm25 import BM25Index
from quickrank.serving.catalog_engine import SERVING_FEATURES, CatalogEngine
from quickrank.serving.catalog_lite import LiteCatalogEngine, NumpyTwoTower, load_torch_checkpoint

BRANDS = ["Acme", "Bose", "Anker", "İpek", "Nike"]
NOUNS = ["usb c cable", "wireless earbuds", "running shoes", "cotton pads", "phone case", "beach towel"]


def small_encoder(seed):
    enc = TwoTowerEncoder(dim=16, seed=seed)
    enc.feat = Featurizer(2 ** 9, 2 ** 9)
    enc.model = TwoTower(enc.feat.dim, 16)
    with torch.no_grad():                          # spread the weights so cosines are not all equal
        enc.model.emb.weight.normal_(0, 0.3)
    return enc


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    d = tmp_path_factory.mktemp("catalog")
    rng = np.random.default_rng(0)
    rows = [(f"P{i:05d}", f"{BRANDS[i % 5]} {NOUNS[i % 6]} {i % 7 + 1} ft model {i}", BRANDS[i % 5],
             ["black", "white", "red"][i % 3]) for i in range(400)]
    corpus = pd.DataFrame(rows, columns=["product_id", "product_title", "product_brand", "product_color"])
    corpus.to_parquet(d / "catalog.parquet", index=False)
    text = (corpus.product_title + " " + corpus.product_brand + " " + corpus.product_color).tolist()
    joblib.dump(BM25Index().fit(text), d / "bm25.joblib")
    small_encoder(1).save(d / "two_tower.pt", half=True)
    small_encoder(2).save(d / "retrieval_two_tower.pt", half=True)
    enc = TwoTowerEncoder.load(d / "two_tower.pt")
    ret = TwoTowerEncoder.load(d / "retrieval_two_tower.pt")
    np.save(d / "rerank_product_vectors_f16.npy", enc.encode(text, "product").astype(np.float16))
    P = ret.encode(text, "product").astype(np.float32)
    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(16), 16, 4, faiss.METRIC_INNER_PRODUCT)
    ivf.train(P)
    ivf.add(P)
    faiss.write_index(ivf, str(d / "faiss_ivf.index"))
    X = rng.normal(size=(2000, len(SERVING_FEATURES))).astype(np.float32)
    y = (X[:, 0] + X[:, 6] + rng.normal(0, 0.5, 2000) > 0).astype(int) + (X[:, 1] > 0.5)
    lgb.train({"objective": "lambdarank", "verbose": -1, "num_leaves": 15}, lgb.Dataset(X, y, group=[20] * 100),
              30).save_model(str(d / "serving_ranker.txt"))
    (d / "serving_report.json").write_text(json.dumps({"nprobe": 2}))
    return d


def test_featurizer_is_shared():
    assert two_tower.Featurizer is featurizer.Featurizer


def test_checkpoint_reader_matches_torch(catalog):
    for name in ("two_tower.pt", "retrieval_two_tower.pt"):
        ref = torch.load(catalog / name, weights_only=True)
        got = load_torch_checkpoint(catalog / name)
        assert got["dim"] == ref["dim"] and got["n_word"] == ref["n_word"]
        for k, v in ref["state"].items():
            assert np.array_equal(got["state"][k], v.numpy()), k


def test_checkpoint_reader_refuses_code(tmp_path):
    class Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo pwned",))
    p = tmp_path / "evil.pt"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("evil/data.pkl", pickle.dumps({"state": Evil()}))
        z.writestr("evil/byteorder", "little")
    with pytest.raises(pickle.UnpicklingError):
        load_torch_checkpoint(p)


def test_numpy_encoder_matches_torch(catalog):
    texts = ["usb c cable 6 ft", "Bose wireless earbuds black", "", "İpek cotton pads", "x"]
    for name in ("two_tower.pt", "retrieval_two_tower.pt"):
        ref, got = TwoTowerEncoder.load(catalog / name), NumpyTwoTower(catalog / name)
        for side in ("query", "product"):
            assert np.allclose(ref.encode(texts, side), got.encode(texts, side), atol=1e-6)


def test_lite_engine_returns_same_results(catalog):
    full, lite = CatalogEngine.load(catalog), LiteCatalogEngine(catalog)
    assert lite.size == full.size == 400
    for q in ["usb c cable 6 ft", "bose earbuds", "ipek cotton pads", "red running shoes nike", "zzz"]:
        a, b = full.search(q, k=20), lite.search(q, k=20)
        assert [h["product_id"] for h in a["results"]] == [h["product_id"] for h in b["results"]], q
        assert [h["retrieved_by"] for h in a["results"]] == [h["retrieved_by"] for h in b["results"]]
        assert [(h["title"], h["brand"], h["color"]) for h in a["results"]] == \
               [(h["title"], h["brand"], h["color"]) for h in b["results"]]
        assert np.allclose([h["score"] for h in a["results"]], [h["score"] for h in b["results"]], atol=1e-6)
        assert a["n_candidates"] == b["n_candidates"]
    # a second start reuses the on-disk caches and still matches
    assert LiteCatalogEngine(catalog).search("usb c cable", k=5)["results"] == lite.search("usb c cable", k=5)["results"]


def test_lite_engine_does_not_need_torch(catalog):
    import subprocess
    import sys
    code = ("import importlib.abc, sys\n"
            "class NoTorch(importlib.abc.MetaPathFinder):\n"        # as if PyTorch were not installed
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] == 'torch': raise ImportError('torch blocked')\n"
            "sys.meta_path.insert(0, NoTorch())\n"
            "from quickrank.serving.catalog_lite import LiteCatalogEngine\n"
            f"n = len(LiteCatalogEngine({str(catalog)!r}).search('usb c cable')['results'])\n"
            "assert 'torch' not in sys.modules\n"
            "print(n)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert int(out.stdout.strip()) > 0

