"""Latency benchmarks.

  1. In-process stage breakdown of SearchEngine.search (no HTTP), cold and warm query caches.
  2. End-to-end HTTP load test against a running uvicorn server, with a keep-alive asyncio client,
     at several concurrency levels.
  (ANN recall/latency on real data lives in quickrank/esci/retrieval.py.)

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


def demo_token(base: str) -> str:
    import urllib.request
    req = urllib.request.Request(base + "/v1/demo/token", data=b'{"persona":"regular"}',
                                 headers={"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=10).read())["access_token"]


async def bench_http(base: str, token: str, art: Path, concurrency: list[int], seconds: float,
                     catalog_queries: list[str] | None = None):
    u = urlparse(base)
    if catalog_queries:
        paths = [f"/v1/catalog/search?q={quote(q)}&k=20" for q in catalog_queries]
    else:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art", default="artifacts")
    ap.add_argument("--out", default=None)
    ap.add_argument("--http", default=None)
    ap.add_argument("--token", default=None)
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--skip", default="", help="comma list of: inprocess")
    ap.add_argument("--catalog-data", default=None, help="data/esci: load-test /v1/catalog/search with test queries")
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
    if a.http:
        token = a.token or demo_token(a.http)
        print("HTTP load: quick-commerce search")
        rep["http"] = asyncio.run(bench_http(a.http, token, art, [int(x) for x in a.concurrency.split(",")],
                                             a.seconds))
        if a.catalog_data:
            import pandas as pd
            t = pd.read_parquet(Path(a.catalog_data) / "task1.parquet", columns=["query", "subset"])
            cq = t[t.subset == "test"]["query"].drop_duplicates().sample(2000, random_state=0).tolist()
            print("HTTP load: catalog search (1.2M products)")
            rep["http_catalog"] = asyncio.run(bench_http(a.http, demo_token(a.http), art,
                                                         [int(x) for x in a.concurrency.split(",")], a.seconds, cq))
    out_path.write_text(json.dumps(rep, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
