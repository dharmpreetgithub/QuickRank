"""Drive the Streamlit demo headlessly (streamlit.testing AppTest) the way a visitor would.

Usage: QR_DEMO_DATA=/path python scripts/demo_smoke.py [--catalog-queries 200] [--data data/esci]

Runs the real demo/streamlit_app.py script: first start (downloads and verifies the release if QR_DEMO_DATA
is empty), Amazon catalog searches (ESCI test queries when --data is given), dark-store search with query
rewriting, and the stock-aware flow (out of stock -> substitutes -> reset). Prints one JSON line per phase
and exits non-zero on any failure or app exception.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "demo" / "streamlit_app.py")


def say(**kw):
    print(json.dumps(kw), flush=True)


def fail(msg):
    say(phase="FAIL", error=msg)
    sys.exit(1)


def ok_run(at):
    if at.exception:
        fail(str([e.value for e in at.exception]))
    return at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog-queries", type=int, default=200)
    ap.add_argument("--data")
    a = ap.parse_args()
    t0 = time.time()
    at = ok_run(AppTest.from_file(APP, default_timeout=3600).run())
    say(phase="first_start", seconds=round(time.time() - t0, 1))
    if len(at.dataframe) < 2 or len(at.dataframe[0].value) != 10:
        fail("catalog results missing on first start")

    queries = ["usb c cable 6 ft", "running shoes women", "iphone 12 case", "dog food grain free"]
    if a.data:
        import pandas as pd
        t1 = pd.read_parquet(Path(a.data) / "task1.parquet", columns=["query", "subset"])
        queries = t1[t1.subset == "test"]["query"].drop_duplicates().sample(a.catalog_queries, random_state=3).tolist()
    lat = []
    for q in queries[:a.catalog_queries]:
        t = time.perf_counter()
        ok_run(at.text_input(key="cat_q").set_value(q).run())
        lat.append((time.perf_counter() - t) * 1e3)
        if len(at.dataframe[0].value) == 0:
            fail(f"no catalog results for {q!r}")
    lat.sort()
    say(phase="catalog", queries=len(lat), page_ms_p50=round(lat[len(lat) // 2], 1),
        page_ms_p95=round(lat[int(len(lat) * 0.95)], 1), top_hit=at.dataframe[0].value["title"][0][:80])

    ok_run(at.text_input(key="ds_q").set_value("doodh 1 litre").run())
    line = next(m.value for m in at.markdown if "understood" in m.value)
    if "milk" not in line:
        fail(f"rewrite failed: {line}")
    ds = at.dataframe[1].value
    if not ds["in stock"].all():
        fail("out-of-stock item shown first")
    top = int(ds["id"].iloc[0])
    ok_run(at.selectbox(key="ds_pick").set_value(top).run())
    ok_run(at.button(key="ds_oos").click().run())
    if top in list(at.dataframe[1].value["id"]) or not at.info:
        fail("stock-aware flow failed")
    ok_run(at.button(key="ds_reset").click().run())
    if top not in list(at.dataframe[1].value["id"]):
        fail("reset failed")
    say(phase="darkstore", rewrite=line, substitutes=at.info[0].value[:120] if at.info else None)
    if "torch" in sys.modules:
        fail("the demo imported PyTorch; it must run without it")
    say(phase="done", seconds=round(time.time() - t0, 1), torch_imported=False)


if __name__ == "__main__":
    main()
