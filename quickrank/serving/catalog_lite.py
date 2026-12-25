"""Memory-lean, PyTorch-free variant of the real-catalog engine, for small free hosts (the Streamlit demo).

It serves the same `artifacts-v2` files with the same code as `CatalogEngine`: `serving_features` and `rrf`
are imported from catalog_engine, BM25 is the same `BM25Index` object, FAISS is the same IVF index, the
ranker is the same LightGBM model. Only *where the bytes live* changes:

  * the two encoders are read straight from the released .pt files (a restricted unpickler that knows the
    three globals torch.save writes) and run in NumPy; their 128 MB float16 embedding tables are
    memory-mapped from the file rather than expanded to float32 in RAM;
  * the FAISS inverted lists, the BM25 matrices and the re-rank vectors are memory-mapped from disk, so the
    OS keeps the hot parts in its page cache and can drop cold parts under memory pressure;
  * product text stays in an Arrow file on disk; only the ~100 candidate rows of a query are read.

`tests/test_catalog_lite.py` and `scripts/compare_lite.py` check that results match `CatalogEngine`.
"""
from __future__ import annotations

import collections
import json
import logging
import pickle
import struct
import time
import zipfile
from pathlib import Path

import faiss
import joblib
import lightgbm as lgb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import scipy.sparse as sp

from quickrank.filelock import atomic_write, exclusive, remove_stale_tmp
from quickrank.models.featurizer import Featurizer
from quickrank.serving.catalog_engine import rrf, serving_features

log = logging.getLogger("quickrank.catalog_lite")

_STORAGE = {"HalfStorage": np.float16, "FloatStorage": np.float32, "DoubleStorage": np.float64,
            "LongStorage": np.int64, "IntStorage": np.int32, "BoolStorage": np.bool_}


def load_torch_checkpoint(path: str | Path) -> dict:
    """Read a torch.save() zip checkpoint without PyTorch. Tensors come back as read-only NumPy arrays that
    memory-map the (stored, uncompressed) tensor data inside the file. Anything other than plain tensors,
    dicts and numbers is refused, so this never executes code from the file."""
    path = str(path)
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split("/")[0]
    if z.read(f"{root}/byteorder") != b"little":
        raise ValueError("big-endian checkpoint")

    def storage(key: str, dtype) -> np.ndarray:
        info = z.getinfo(f"{root}/data/{key}")
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError("compressed tensor storage")
        with open(path, "rb") as f:            # data starts after the local file header
            f.seek(info.header_offset)
            h = f.read(30)
            n_name, n_extra = struct.unpack("<HH", h[26:30])
        n = info.file_size // np.dtype(dtype).itemsize
        if n == 0:
            return np.zeros(0, dtype)
        return np.memmap(path, dtype=dtype, mode="r", offset=info.header_offset + 30 + n_name + n_extra, shape=(n,))

    def rebuild(stor, offset, size, stride, *_):
        size, stride = tuple(size), tuple(stride)
        n = int(np.prod(size)) if size else 1
        expected = tuple(int(np.prod(size[i + 1:])) for i in range(len(size)))
        if stride != expected:
            raise ValueError("non-contiguous tensor")
        return stor[offset:offset + n].reshape(size)

    class Restricted(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return rebuild
            if module == "torch" and name in _STORAGE:
                return name
            raise pickle.UnpicklingError(f"refusing {module}.{name}")

        def persistent_load(self, pid):
            kind, stype, key, _location, _numel = pid
            if kind != "storage":
                raise pickle.UnpicklingError(kind)
            return storage(key, _STORAGE[stype])

    with z.open(f"{root}/data.pkl") as f:
        return Restricted(f).load()


class NumpyTwoTower:
    """Inference-only two-tower encoder: EmbeddingBag(sum) -> Linear -> tanh -> Linear -> L2 normalise,
    the same computation as quickrank.models.two_tower.TwoTower, on the released weights."""

    def __init__(self, path: str | Path):
        d = load_torch_checkpoint(path)
        s = d["state"]
        self.feat = Featurizer(d["n_word"], d["n_char"])
        self.emb = s["emb.weight"]                       # (vocab, dim) float16, memory-mapped
        self.heads = {side: [(np.asarray(s[f"{p}.{i}.weight"], np.float32), np.asarray(s[f"{p}.{i}.bias"], np.float32))
                             for i in (0, 2)] for side, p in (("query", "q_head"), ("product", "p_head"))}
        self.dim = self.emb.shape[1]

    def encode(self, texts: list[str], side: str) -> np.ndarray:
        X = self.feat.transform(texts)
        h = np.zeros((X.shape[0], self.dim), np.float32)
        lens = np.diff(X.indptr)
        if X.nnz:
            rows = np.flatnonzero(lens)
            E = self.emb[X.indices].astype(np.float32) * X.data[:, None]
            h[rows] = np.add.reduceat(E, X.indptr[:-1][rows], axis=0)
        (w0, b0), (w2, b2) = self.heads[side]
        out = np.tanh(h @ w0.T + b0) @ w2.T + b2
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


_PARTS = ("data", "indices", "indptr")


def _part(prefix: Path, k: str) -> Path:
    return prefix.with_name(f"{prefix.name}.{k}.npy")


def _save_sparse(m: sp.csr_matrix | sp.csc_matrix, prefix: Path) -> None:
    """Store a sparse matrix's three arrays as .npy files, each written atomically (complete or absent)."""
    for k in _PARTS:
        f = _part(prefix, k)
        if not f.exists():
            def write(tmp, arr=getattr(m, k)):
                with open(tmp, "wb") as fh:
                    np.save(fh, arr)
            atomic_write(f, write)


def _load_sparse(cls, shape: tuple[int, int], dtype, prefix: Path):
    """Rebuild a sparse matrix over memory-mapped arrays, checking they are consistent with its shape."""
    data, indices, indptr = (np.load(_part(prefix, k), mmap_mode="r") for k in _PARTS)
    major = shape[0] if cls is sp.csr_matrix else shape[1]
    if len(indptr) != major + 1 or len(data) != len(indices) or int(indptr[-1]) != len(data) or data.dtype != dtype:
        raise ValueError(f"inconsistent cache {prefix.name}")
    out = cls(shape, dtype=dtype)
    out.data, out.indices, out.indptr = data, indices, indptr      # assign directly: the constructor would copy
    return out


class _StringColumn:
    """Random access to one Arrow string column without materialising it: offsets and UTF-8 bytes are
    views of the memory-mapped file, so reading row i touches only that row's bytes."""

    def __init__(self, col: pa.ChunkedArray):
        a = col.chunk(0) if col.num_chunks == 1 else col.combine_chunks()
        if a.null_count:
            raise ValueError("null strings in catalog")
        off_t = np.int64 if pa.types.is_large_string(a.type) else np.int32
        _, offsets, data = a.buffers()
        self.off = np.frombuffer(offsets, dtype=off_t)[a.offset:a.offset + len(a) + 1]
        self.data = memoryview(data)

    def __getitem__(self, i: int) -> str:
        return str(self.data[self.off[i]:self.off[i + 1]], "utf-8")


class LiteCatalogEngine:
    """Drop-in for CatalogEngine.search(); same inputs, same output shape."""

    def __init__(self, d: str | Path, threads: int = 2):
        d = Path(d)
        faiss.omp_set_num_threads(threads)
        bm25 = joblib.load(d / "bm25.joblib")
        cache = d / ".lite"
        cache.mkdir(exist_ok=True)
        # one builder at a time (visitors are threads; a second process waits too)
        with exclusive(cache / ".lock"):
            remove_stale_tmp(cache)
            try:
                self._open_cache(d, cache, bm25)
            except (OSError, ValueError, pa.ArrowInvalid) as e:
                # a cache file is unreadable or inconsistent (e.g. cut short by an interrupted start before
                # writes were atomic): drop the cache and rebuild it from the release files once
                log.warning("rebuilding demo cache in %s: %s", cache, e)
                for f in cache.glob("*"):
                    if f.name != ".lock":
                        f.unlink()
                self._open_cache(d, cache, bm25)
        self.bm25 = bm25
        self.index = faiss.read_index(str(d / "faiss_ivf.index"), faiss.IO_FLAG_MMAP)
        self.pvec = np.load(d / "rerank_product_vectors_f16.npy", mmap_mode="r")
        self.retrieval_encoder = NumpyTwoTower(d / "retrieval_two_tower.pt")
        self.encoder = NumpyTwoTower(d / "two_tower.pt")
        self.ranker = lgb.Booster(model_file=str(d / "serving_ranker.txt"))
        self.meta = json.loads((d / "serving_report.json").read_text()) if (d / "serving_report.json").exists() else {}
        self.index.nprobe = self.meta.get("nprobe", 32)

    def _open_cache(self, d: Path, cache: Path, bm25) -> None:
        # product text -> uncompressed Arrow IPC file, memory-mapped (built once)
        arrow = cache / "catalog.arrow"
        if not arrow.exists():
            t = pq.read_table(d / "catalog.parquet").combine_chunks()      # one chunk per column

            def write(tmp):
                with pa.OSFile(str(tmp), "wb") as sink, ipc.new_file(sink, t.schema) as w:
                    w.write_table(t)
            atomic_write(arrow, write)
            del t
        self.table = ipc.open_file(pa.memory_map(str(arrow), "r")).read_all()
        if self.table.num_rows != pq.ParquetFile(d / "catalog.parquet").metadata.num_rows:
            raise ValueError("catalog.arrow does not match catalog.parquet")
        self._text = {c: _StringColumn(self.table.column(c)) for c in self.table.column_names}
        # BM25: same object, its matrices swapped for memory-mapped copies (CSC built once, as CatalogEngine does)
        W = bm25.W if bm25.W.format == "csr" else bm25.W.tocsr()
        shape, dtype = W.shape, W.dtype
        if not all(_part(cache / "bm25_csc", k).exists() for k in _PARTS):
            _save_sparse(W.tocsc(), cache / "bm25_csc")
        _save_sparse(W, cache / "bm25_csr")
        Wc = _load_sparse(sp.csc_matrix, shape, dtype, cache / "bm25_csc")
        Wr = _load_sparse(sp.csr_matrix, shape, dtype, cache / "bm25_csr")
        bm25.W, bm25._Wc = Wr, Wc

    @property
    def size(self) -> int:
        return self.table.num_rows

    def _rows(self, ids: np.ndarray, cols: list[str]) -> dict[str, list]:
        return {c: [self._text[c][int(i)] for i in ids] for c in cols}

    def search(self, q: str, k: int = 20, depth: int = 200, rerank: int = 100) -> dict:
        t = {}
        t0 = time.perf_counter()
        lex, _ = self.bm25.search(q, depth)
        t["bm25"] = (time.perf_counter() - t0) * 1e3
        t1 = time.perf_counter()
        _, I = self.index.search(self.retrieval_encoder.encode([q], "query").astype(np.float32), depth)
        dense = I[0][I[0] >= 0]
        t["dense"] = (time.perf_counter() - t1) * 1e3
        t2 = time.perf_counter()
        ids, src = rrf([("bm25", lex), ("dense", dense)])
        ids = ids[:rerank]
        t["fuse"] = (time.perf_counter() - t2) * 1e3
        t3 = time.perf_counter()
        if len(ids):
            r = self._rows(ids, ["product_title", "product_brand"])
            # Arrow's utf8_lower, as pandas' string dtype uses in CatalogEngine (differs from str.lower on
            # e.g. Turkish dotted I and Greek final sigma: 2 titles and 4 brands in the catalog)
            titles = dict(zip(ids.tolist(), pc.utf8_lower(pa.array(r["product_title"])).to_pylist()))
            brands = dict(zip(ids.tolist(), pc.utf8_lower(pa.array(r["product_brand"])).to_pylist()))
            qv = self.encoder.encode([q], "query").astype(np.float32)
            X = serving_features([q] * len(ids), ids, self.bm25, np.repeat(qv, len(ids), 0), self.pvec,
                                 titles, brands)
            s = self.ranker.predict(X)
            order = np.argsort(-s, kind="stable")[:k]
            ids, s = ids[order], s[order]
        else:
            s = np.array([])
        t["rerank"] = (time.perf_counter() - t3) * 1e3
        rows = self._rows(ids, ["product_id", "product_title", "product_brand", "product_color"]) if len(ids) else {}
        results = [{"product_id": rows["product_id"][j], "title": rows["product_title"][j],
                    "brand": rows["product_brand"][j], "color": rows["product_color"][j], "score": float(sc),
                    "retrieved_by": src[int(i)]} for j, (sc, i) in enumerate(zip(s, ids))]
        t["total"] = (time.perf_counter() - t0) * 1e3
        return {"query": q, "n_candidates": int(len(src)), "model": "lightgbm_lambdamart",
                "timings_ms": {kk: round(v, 3) for kk, v in t.items()}, "results": results}
