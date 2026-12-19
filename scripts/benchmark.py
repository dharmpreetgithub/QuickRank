"""Latency benchmarks.

  1. In-process stage breakdown of SearchEngine.search (no HTTP), cold and warm query caches.
  2. End-to-end HTTP load test against a running uvicorn server, with a keep-alive asyncio client,
     at several concurrency levels.
  3. ANN (IVF) recall@100 and latency vs exact search, on the catalog and on a synthetic 200k-vector set.

Usage:
  python scripts/benchmark.py --art artifacts --out artifacts/benchmark.json [--http http://127.0.0.1:8000 --token T]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import platform
import sys
import time
from pathlib import Path
from urllib.parse import quote, urlparse

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quickrank.artifacts import load_bundle  # noqa: E402
from quickrank.retrieval.dense import IVFIndex  # noqa: E402


def pct(a, q):
    return float(np.percentile(np.asarray(a), q))


def summary(lat_ms):
    return {"n": len(lat_ms), "p50_ms": pct(lat_ms, 50), "p95_ms": pct(lat_ms, 95), "p99_ms": pct(lat_ms, 99),
            "mean_ms": float(np.mean(lat_ms))}


def test_queries(art: Path, n: int, seed=0):
    s = joblib.load(art / "sim" / "hidden_truth.joblib")["sessions"]
    s = s[s.day >= 24].sample(n, random_state=seed)
    return s[["query", "user_id", "store_id"]].values.tolist()


def bench_inprocess(art: Path, n: int):
    b = load_bundle(art)
    eng = b.engine
    qty_stock = np.ones(len(b.products), dtype=bool)
    from quickrank.storage import db
    conn = db.connect(art / "quickrank.db")
    qty, _ = db.read_inventory(conn, b.n_stores, len(b.products))
    qs = test_queries(art, n)
    out = {}
    for label in ("cold_parse_and_retrieval", "warm"):
        stages: dict[str, list] = {}
        for q, u, st in qs:
            res = eng.search(q, int(u), qty[int(st)] > 0, k=20)
            for k, v in res.timings_ms.items():
                stages.setdefault(k, []).append(v)
        out[label] = {k: summary(v) for k, v in stages.items()}
    del qty_stock
    return out


async def _http_worker(host, port, path_iter, token, lat, errors, stop_at):
    r, w = await asyncio.open_connection(host, port)
    try:
        while time.perf_counter() < stop_at:
            path = next(path_iter)
            req = (f"GET {path} HTTP/1.1\r\nHost: {host}\r\nAuthorization: Bearer {token}\r\n"
                   f"Connection: keep-alive\r\n\r\n").encode()
            t0 = time.perf_counter()
            w.write(req)
            await w.drain()
            status = int((await r.readline()).split()[1])
            clen = 0
            while True:
                line = await r.readline()
                if line in (b"\r\n", b""):
                    break
                k, _, v = line.decode().partition(":")
                if k.lower() == "content-length":
                    clen = int(v)
            await r.readexactly(clen)
            lat.append((time.perf_counter() - t0) * 1e3)
            if status != 200:
                errors.append(status)
    finally:
        w.close()


async def bench_http(base: str, token: str, art: Path, concurrency: list[int], seconds: float):
    u = urlparse(base)
    qs = test_queries(art, 4000, seed=1)
    paths = [f"/v1/search?q={quote(q)}&store_id={int(s)}&limit=20" for q, _, s in qs]
    results = {}
    for c in concurrency:
        it = iter(paths * 100)
        lat, errors = [], []
        t0 = time.perf_counter()
        await asyncio.gather(*[_http_worker(u.hostname, u.port, it, token, lat, errors, t0 + seconds)
                               for _ in range(c)])
        dur = time.perf_counter() - t0
        results[f"concurrency_{c}"] = {**summary(lat), "throughput_rps": len(lat) / dur, "errors": len(errors),
                                       "seconds": dur}
        print(f"  c={c}: {results[f'concurrency_{c}']}")
    return results


def bench_ann(art: Path):
    r = joblib.load(art / "models" / "retrieval.joblib")
    out = {}
    rng = np.random.default_rng(0)
    for label, X, nlist in [("catalog", r["prod_vecs"].astype(np.float32), 48), ("synthetic_200k", None, 512)]:
        if X is None:
            # 200k vectors: catalog vectors + Gaussian perturbation, re-normalised (clustered like real embeddings)
            base = r["prod_vecs"].astype(np.float32)
            idx = rng.integers(0, len(base), 200_000)
            X = base[idx] + rng.normal(0, 0.15, (200_000, base.shape[1])).astype(np.float32)
            X /= np.linalg.norm(X, axis=1, keepdims=True)
        t = time.perf_counter()
        ivf = IVFIndex(nlist).build(X)
        build_s = time.perf_counter() - t
        qi = rng.integers(0, len(X), 300)
        Q = X[qi] + rng.normal(0, 0.1, (300, X.shape[1])).astype(np.float32)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True)
        exact_lat, exact_ids = [], []
        for q in Q:
            t = time.perf_counter(); ids, _ = ivf.exact(q, 100); exact_lat.append((time.perf_counter() - t) * 1e3)
            exact_ids.append(set(ids.tolist()))
        rows = {"n_vectors": len(X), "nlist": nlist, "build_seconds": build_s, "exact": summary(exact_lat)}
        for nprobe in (1, 4, 8, 16, 32):
            lat, rec = [], []
            for q, ex in zip(Q, exact_ids):
                t = time.perf_counter(); ids, _ = ivf.search(q, 100, nprobe); lat.append((time.perf_counter() - t) * 1e3)
                rec.append(len(ex & set(ids.tolist())) / 100)
            rows[f"nprobe_{nprobe}"] = {"recall_at_100": float(np.mean(rec)), **summary(lat)}
        out[label] = rows
        print(f"  ANN {label}: " + ", ".join(f"{k}: R={v['recall_at_100']:.3f} p50={v['p50_ms']:.2f}ms"
                                            for k, v in rows.items() if k.startswith("nprobe")) +
              f", exact p50={rows['exact']['p50_ms']:.2f}ms")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--out", default=None)
    ap.add_argument("--http", default=None)
    ap.add_argument("--token", default=None)
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--skip", default="", help="comma list of: inprocess,ann")
    a = ap.parse_args()
    art = Path(a.art)
    out_path = Path(a.out) if a.out else art / "benchmark.json"
    rep = json.loads(out_path.read_text()) if out_path.exists() else {}
    import os
    rep["machine"] = {"python": platform.python_version(), "cpu_count": os.cpu_count(), "platform": platform.platform()}
    if "inprocess" not in a.skip:
        print("in-process stage latency")
        rep["inprocess"] = bench_inprocess(art, 3000)
        print(json.dumps(rep["inprocess"]["warm"]["total"]))
    if "ann" not in a.skip:
        print("ANN")
        rep["ann"] = bench_ann(art)
    if a.http:
        print("HTTP load")
        rep["http"] = asyncio.run(bench_http(a.http, a.token, art, [int(x) for x in a.concurrency.split(",")],
                                             a.seconds))
    out_path.write_text(json.dumps(rep, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
