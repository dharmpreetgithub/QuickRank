# Public demo (Streamlit Community Cloud)

**Live:** https://quickrank-wfs3g7tokmfmh7wiwxq2kp.streamlit.app, deployed by the owner from branch `main` (file `demo/streamlit_app.py`) on
25 Dec 2026. This is the only public deployment: the FastAPI API is not publicly deployed.

**Checked in a browser on the live app (25–26 Dec 2026):** Amazon catalog search, dark-store search with
query rewriting and typo correction, out-of-stock substitutes, the out-of-stock → reset flow and the About
page.

**Reboot and recovery test (26 Dec 2026).** The owner rebooted the app from share.streamlit.io and the
first visit afterwards was observed:

- The reboot starts the app on a fresh disk, so the first visitor saw "First start: downloading the
  artifacts-v2 model release" followed by "Release verified (1,318,098,891 bytes, 13 s)", the exact size
  of the release, checked against its SHA-256.
- The next visit showed no download and loaded in under 7 s: the verified copy was reused. A fresh visit
  before the reboot also reused it.
- After the reboot: "wireless earbuds for running" (316 candidates, 31 ms) and "usb c cable 6 ft" (341
  candidates, 46 ms) on the catalog; "doodh 1 litre" → milk, 1000 ml, and "amul buter 500g" → amul
  butter (buter → butter), 500 g, in the dark store. Setting "Neeldhara Garlic Butter 500 g" out of stock
  removed it from the results and listed two in-stock substitutes; "Reset this store" restored it.

**The storefront (live on `main` since 27 Dec 2026, merged in PRs #9–#11).** The tabbed demo page above was
replaced by a quick-commerce storefront: header with store and delivery estimate, one
search box with instant suggestions, category tiles and shelves, category pages with filters, product
pages, a cart drawer, store and shopper switching, a demo checkout and a "How QuickRank works" page.
It also hosts the shopping assistant ("Ask"). **Measured on the deployed app (27 Dec 2026)**, read from the
process and its container on the page itself (`data-mem-*`): 0.5–0.65 GB resident after full desktop and mobile
journeys, 1.3 GB peak during the first-start download and checksum, under a 3,072 MB container limit.

| On screen | Source |
|---|---|
| Search results, typo and Hinglish handling, pack sizes, ranking, substitutes, "Picked for you" | **real models** from `artifacts-v2` (`SearchEngine`: hybrid retrieval, click-debiased LambdaMART, stock-aware rules) |
| Grocery products, brands, prices, pack sizes | **simulated** catalogue of 3,355 SKUs (no real prices or MRPs, so no discounts are shown). 80 of them are not listed in the storefront: see "Known simulator bug" below |
| Stores, stock, "only N left", bestsellers, shoppers' histories | **simulated** (24 dark stores, 4,000 simulated shoppers' logs) |
| Delivery time and fee, checkout, order number | **simulated**, labelled on screen; no order, payment or delivery happens |
| "From the Amazon catalogue" results under each search | **real data**: 1,215,854 ESCI products ranked by `LiteCatalogEngine`; view only, because the dataset has no prices or images |
| Product pictures | neither dataset has images; an original illustration per product type (66 types; `demo/storefront/icons.js`), labelled as an illustration; a type without one gets a neutral labelled placeholder, never another product's picture |
| Metrics on "How QuickRank works" | read at start-up from the release's evaluation reports, not typed into the page |

How it is built: Streamlit stays the host (it is the only free, no-card host with enough memory; a separate
React frontend would need the FastAPI service hosted, which is not possible for free). The page is one
Streamlit custom component (`demo/storefront/storefront.js` and `.css`, mounted in the page, no iframe)
that renders the UI and sends each action as an event. `quickrank/storefront/shop.py` handles the event with the engines
and returns the next view; the cart and all totals are computed in Python. Suggestions come instantly from
the catalogue's real product, brand and type names in the browser; the search itself runs on the server,
350 ms after typing stops or on Enter. The "Hosted with Streamlit" badge of Community Cloud remains.

Testing: `tests/test_shop.py` (15 tests: stock-aware results, filters, sorting, cart limits and totals,
store switch with swap, demo order, event validation, the no-keyword-match notice); `scripts/demo_smoke.py` (release download, app start
and a scripted visitor session on the real release); `scripts/storefront_e2e.py` (56 checks in headless
Chrome at 1280 px and 375 px: every control, filters, sorting, cart steppers including rapid clicks,
store and shopper switching, checkout, recent searches, and no JavaScript errors), `scripts/commerce_e2e.py`
(35 checks: wishlist, orders, tracking, cancel, reorder, coupons, persistence) and `scripts/discovery_e2e.py`
(14 checks: collections, price bands, pack sizes, suggestions, the no-keyword-match notice). CI runs all of them.
After both browser runs the local server used 431 MB RSS.

**Known simulator bug (found testing the live storefront, 27 Dec 2026).** `quickrank/data/simulator.py`
scales a pack's price by its size divided by the type's first listed size. Three types list sizes in two
units, so grams were divided by pieces: "Apple 1 kg" came out at Rs 11,636–27,267 (25 SKUs), "Mango 6 pc"
at Rs 1–2 (26) and "Bathing Soap 4 pc" at Rs 2–4 (29). The storefront hides these 80 SKUs (`mispriced()` in
`quickrank/storefront/shop.py`, which hides whatever `quickrank/data/catalog_checks.py` reports as an error) instead of
inventing prices; the models and evaluation reports are unchanged.

*Fixed in code (branch `dev/pricing-fix`), not yet in a release.* `quickrank/data/pricing.py` converts
pieces with each type's declared piece weight (`PIECE_SIZE`: apple 180 g, mango 250 g, soap bar 100 g) and
raises `UnitMismatch` instead of comparing grams with pieces. Tissue packs were changed from "100 pc" to
"12 pc" (a 100-roll pack at Rs 1,600–2,600 is not a quick-commerce SKU; this is a realism change, not a
units bug). The corrected simulator gives the same 3,355 products with 97.1% of prices unchanged, and the
catalogue checks find no issues ([CATALOG_VALIDATION.md](CATALOG_VALIDATION.md)). Price is a ranking
feature (`log_price`, `price_z_in_type`) and part of substitute scoring, so the models were retrained on the
corrected world and compared on the same test sessions: no regression, NDCG@10 0.8228 → 0.8232
([MODEL_COMPARISON_V3.md](MODEL_COMPARISON_V3.md)). That v3 candidate is not published; until it is, the
demo serves artifacts-v2 with the 80 mis-priced SKUs hidden.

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
| Stock changes | per visitor: a demo order takes its items out of that visitor's view of the store, cancelling puts them back; the shared stock is never written | sandboxed demo token or `inventory:write` events |
| Visitor state | cart, wishlist, recently viewed, demo orders, store and shopper kept in the browser's `localStorage` and re-validated by Python on the next visit (chat and assistant proposals are never saved) | n/a |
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

**Memory, measured** (`artifacts/demo/memory.json`, measured on the tabbed page before the storefront).
The real Streamlit script was driven by the smoke test of that version: ESCI test queries on the catalog,
the dark-store rewrite, and the out-of-stock → substitutes → reset flow. It ran inside a Linux memory cgroup with a hard limit, counting page cache and
with no swap, on 2 CPU cores.

| Run | Limit | Result | Peak anonymous memory | Peak mapped index pages | First start | Catalog page refresh p50 |
|---|---|---|---|---|---|---|
| first start, empty folder (real 1.3 GB download) | 2.7 GB | passed, 0 OOM | 1.22 GB | 1.65 GB | 18.7 s | 33 ms |
| first start, empty folder | 1.5 GB | passed, 0 OOM | 1.21 GB | 0.97 GB | 17.5 s | 46 ms |
| restart, release on disk, cold cache | 2.0 GB | passed, 0 OOM | 0.40 GB | 1.52 GB | 2.9 s | 40 ms |
| restart, release on disk, cold cache | 1.5 GB | passed, 0 OOM | 0.40 GB | 0.99 GB | 2.9 s | 46 ms |

Anonymous memory is what the process must hold. Mapped index pages are file cache, which the kernel
reclaims under pressure, so a tighter limit costs latency, not correctness. The 1.2 GB first-start peak
comes from building the on-disk BM25 and Arrow files once. The demo never imports PyTorch.

Not measured: Streamlit Community Cloud's own memory accounting and disk space (the release needs about
2.5 GB unpacked); the deployed app has run there, which shows both were sufficient in practice.

## Code updates under a running app

Streamlit Community Cloud pulls new commits into a running app and re-runs the script, but modules imported
earlier stay loaded. After the merge of #13–#17 that made new app code run against the old `Session` class
(`AttributeError: 'Session' object has no attribute 'restored'`) until the process restarted. The app now drops
every `quickrank` module when any file under `quickrank/` changed (`_fresh_quickrank_modules`), keys the shop
cache on all of that code, and replaces session objects built by the old classes; the visitor's browser snapshot
restores the visit.

## First start is crash-safe and runs once

The first start downloads the release and builds three small on-disk indexes (an Arrow copy of the product
text and the BM25 matrices as `.npy` files). Two things could go wrong, and both are handled:

- **Interrupted start** (the app killed, a crash, a dropped connection). The release is unpacked into a
  private staging folder while its SHA-256 is computed. It is renamed into place, with its `.verified`
  marker, only after the checksum matches, so the data folder is either absent or complete. Each index
  file is written to a temporary name, flushed and renamed (`quickrank/filelock.py`), so a reader never
  sees half a file. Temporary files and staging folders left by a killed process are removed at the next
  start. A cache file that is still unreadable or inconsistent with its matrix shape, as an older version
  could leave, is deleted and rebuilt from the release.
- **Concurrent visitors.** Streamlit serves each visitor on a thread. The download and the index build
  each hold an exclusive lock (a thread lock plus an OS file lock, so separate processes wait too). A
  visitor who arrives during someone else's first start sees "Another visitor is downloading the model
  release right now" and then uses the same verified copy.

Tests that reproduce each case: `tests/test_demo_release.py` covers 6 threads and 2 processes arriving at
once (one download), a dropped connection, a checksum mismatch, a killed start and an older unverified
copy. `tests/test_catalog_lite.py` covers a write that fails halfway, a process killed mid-write, a
truncated file from an older version and 4 concurrent builds; after each, results still match
`CatalogEngine`.

## Deploying it

The live app was deployed this way from `main`.

1. Sign in at share.streamlit.io with the GitHub account that owns the repository (no payment card).
2. **Create app**: repository `dharmpreetgithub/QuickRank`, branch `main`, main file
   `demo/streamlit_app.py`. Under Advanced settings pick Python 3.13
   if it is offered (the pins were tested with 3.13). Deploy.
3. Streamlit installs `demo/requirements.txt` (the root requirements without PyTorch and uvicorn), and on
   first start the app downloads and verifies `artifacts-v2`. Later pushes to `main` redeploy automatically.

### Moving the app to another branch (how the move to `main` was done)

Community Cloud identifies an app by its repository, branch and main file, and has no setting to change
the branch of an existing app. Changing those coordinates without preparation can lose admin access to the
old app. The move from `dev/streamlit-demo` to `main` followed these steps; steps 1–3 and 5 are done,
steps 4 and 6 wait for the owner's approval (the old app still runs from `dev/streamlit-demo`):

1. Merge the PR and wait for CI on `main` to pass. The current app keeps running from `dev/streamlit-demo`.
2. On share.streamlit.io, **Create app** with repository `dharmpreetgithub/QuickRank`, branch `main`, main
   file `demo/streamlit_app.py` (Python 3.13 if offered). It gets a new address.
3. Test the new app: catalog search, the dark store, out-of-stock substitutes, a reboot.
4. Delete the old app (the one on `dev/streamlit-demo`). To keep a custom subdomain, free it on the old app
   first, then set it on the new one under App settings → General.
5. Update the live URL in this file and the README.
6. Only now delete the `dev/streamlit-demo` (and `lite/streamlit-demo`) branches. Deleting a branch an app
   still runs from breaks that app.

Run it locally the same way: `pip install -r demo/requirements.txt && streamlit run demo/streamlit_app.py`.
