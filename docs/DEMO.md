# Public demo (Streamlit Community Cloud)

**What it is.** A Streamlit page (`demo/streamlit_app.py`) that runs QuickRank's two engines in-process and
lets anyone search them. It is the *public demo only*. **It does not expose the FastAPI API.** The service
in `quickrank/serving/app.py` (`/v1/search`, `/v1/catalog/search`, auth, inventory events, metrics) is the
production interface. It is built as the Docker image and tested in CI on every push (see DEPLOYMENT.md),
but no free host could run it publicly without a payment card.

**Why Streamlit.** The FastAPI service needs about 3.7 GB of RAM. The free hosts with that much memory
(Oracle Cloud Always Free, AWS, Google Cloud) all require a payment card at sign-up, Hugging Face requires
PRO for Docker Spaces, and the no-card container hosts (Render, Railway, Koyeb) offer 512 MB to 1 GB.
Streamlit Community Cloud needs only a GitHub sign-in and documents limits of about 2.7 GB of memory and
up to 2 CPU cores. It puts an app to sleep after 12 hours without visitors; the next visit wakes it.

## What runs, and what is the same as the API

| | Demo | FastAPI service |
|---|---|---|
| Amazon catalog (real) | all 1,215,854 products; BM25 + two-tower/FAISS IVF + RRF + LightGBM | same |
| Model files | release `artifacts-v2`, downloaded on first start and checked against its SHA-256 | same release, baked into the image |
| Catalog engine | `LiteCatalogEngine` (`quickrank/serving/catalog_lite.py`) | `CatalogEngine` |
| Dark store (simulated) | the same `SearchEngine`: query understanding, personas, stock-aware ranking, substitutes | same |
| Stock changes | per visitor, in memory, never saved | sandboxed demo token or `inventory:write` events |
| API, auth, rate limits, Prometheus metrics, Redis cache | not exposed | yes |

`LiteCatalogEngine` reuses `serving_features`, `rrf`, the `BM25Index` object, the FAISS index and the
LightGBM model of `CatalogEngine`. It changes only where the bytes live:

- The two encoders are read from the released `.pt` files without PyTorch, by a restricted unpickler that
  accepts only plain tensors and refuses any other object. They run in NumPy, and their float16 embedding
  tables are memory-mapped from the file.
- The FAISS inverted lists, the BM25 matrices and the re-rank vectors are memory-mapped from disk, so the
  operating system keeps hot pages in its cache and can drop cold ones under memory pressure. This is the
  same approach as Lucene and other search engines.
- Product text sits in an Arrow file on disk. Only the ~100 candidate rows of a query are read, and they
  are lower-cased with Arrow's `utf8_lower`, as pandas does in `CatalogEngine`.

Two supporting changes, which leave behaviour unchanged: the text featuriser moved to
`quickrank/models/featurizer.py` (still importable from `two_tower`), and `catalog_engine.py` imports the
PyTorch encoder inside `load()`. All existing tests and the CI Docker smoke test cover both.

## Verification

**Same results** (`scripts/compare_lite.py`, `artifacts/demo/lite_equivalence.json`). Both engines were run
on all 8,956 ESCI test queries with the `artifacts-v2` files, top 20 each:

- **8,955 of 8,956 queries return the identical ordered top-20 list** (99.99%).
- **End-to-end NDCG@10 on the 2,000 evaluation queries is identical:** 0.23569 for both, equal to the
  release report.
- The one difference ("slowtide beach towel") has identical retrieval. NumPy's and PyTorch's matrix code
  round differently by 4.5e-8, which moves one candidate's cosine feature by 1.2e-7 across a LightGBM split
  threshold. Its score changes by 0.025.
- Median latency per query: 8.8 ms for the demo engine and 7.7 ms for the API engine (p95: 11.7 ms and
  10.6 ms), on the 2-vCPU development machine.

`tests/test_catalog_lite.py` runs in CI on a small catalog built in the same file layout. It checks:

- that the checkpoint reader returns exactly what `torch.load` returns, and refuses code;
- that the NumPy encoder matches PyTorch to 1e-6;
- that both engines return the same products, order, fields and scores;
- that the demo engine imports and runs with PyTorch blocked.

**Memory, measured** (`artifacts/demo/memory.json`). The real Streamlit script was driven by
`scripts/demo_smoke.py`: ESCI test queries on the catalog, the dark-store rewrite, and the out-of-stock →
substitutes → reset flow. It ran inside a Linux memory cgroup with a hard limit, counting page cache and
with no swap, on 2 CPU cores.

| Run | Limit | Result | Peak anonymous memory | Peak mapped index pages | First start | Catalog page refresh p50 |
|---|---|---|---|---|---|---|
| first start, empty folder (real 1.3 GB download) | 2.7 GB | passed, 0 OOM | 1.10 GB | 1.73 GB | 21.6 s | 31 ms |
| first start, empty folder | 1.5 GB | passed, 0 OOM | 1.11 GB | 0.97 GB | 17.5 s | 41 ms |
| restart, release on disk, cold cache | 2.0 GB | passed, 0 OOM | 0.40 GB | 1.51 GB | 2.7 s | 35 ms |
| restart, release on disk, cold cache | 1.5 GB | passed, 0 OOM | 0.41 GB | 1.00 GB | 2.9 s | 42 ms |

Anonymous memory is what the process must hold. Mapped index pages are file cache, which the kernel
reclaims under pressure, so a tighter limit costs latency, not correctness. The 1.1 GB first-start peak
comes from building the on-disk BM25 and Arrow files once. The demo never imports PyTorch.

Not verified here: Streamlit Community Cloud itself (the demo runs there only after the owner deploys it),
its disk space (the release needs about 2.5 GB unpacked), and its download speed from GitHub, which sets
the first-start time.

## Deploying it

1. Sign in at share.streamlit.io with the GitHub account that owns the repository (no payment card).
2. **Create app**: repository `dharmpreetgithub/QuickRank`, the branch to serve (`main` once merged; the
   review branch works too), main file `demo/streamlit_app.py`. Under Advanced settings pick Python 3.13
   if it is offered (the pins were tested with 3.13). Deploy.
3. Streamlit installs `demo/requirements.txt` (the root requirements without PyTorch and uvicorn), and on
   first start the app downloads and verifies `artifacts-v2`. Later pushes to `main` redeploy automatically.

Run it locally the same way: `pip install -r demo/requirements.txt && streamlit run demo/streamlit_app.py`.
