# QuickRank

[![ci](https://github.com/dharmpreetgithub/QuickRank/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dharmpreetgithub/QuickRank/actions/workflows/ci.yml)

**[▶ Live demo](https://quickrank-wfs3g7tokmfmh7wiwxq2kp.streamlit.app)** · **[GitHub repository](https://github.com/dharmpreetgithub/QuickRank)** · [Architecture](docs/ARCHITECTURE.md) · [Evaluation](docs/EVALUATION.md) · [API](docs/API.md) · [Demo walkthrough](docs/DEMO_WALKTHROUGH.md)

**Stock-aware, personalised product search and ranking for 10-minute grocery delivery, with a demo storefront
and a rule-based shopping assistant.** QuickRank understands how people type (`pyaaz 1kg`, `doodh`, `mlik`),
finds candidates with keyword and embedding search, ranks them with LambdaMART trained on position-debiased
clicks, and never shows what the shopper's dark store can't deliver right now. The same retrieval and ranking
stack is evaluated on real Amazon search data (1.2M products, human relevance labels).

**Live demo:** [quickrank-wfs3g7tokmfmh7wiwxq2kp.streamlit.app](https://quickrank-wfs3g7tokmfmh7wiwxq2kp.streamlit.app)
(Streamlit Community Cloud, deployed from `main`). Community Cloud puts the app to sleep after 12 hours without visitors; the next visit wakes it,
which can take a few minutes.

> QuickRank is a portfolio project. It is not affiliated with, or integrated with, Blinkit, Zepto, Instamart or
> Amazon. In the demo store, the products, prices, stock, stores, shoppers, coupons, orders and delivery are all
> simulated, and nothing is ordered, paid for or delivered. Only the Amazon catalogue search uses real data.

[![QuickRank homepage: open the live demo](docs/screenshots/home_desktop.png)](https://quickrank-wfs3g7tokmfmh7wiwxq2kp.streamlit.app)

## Contents

[Problem](#the-problem) · [What it does](#what-it-does) · [Architecture](#architecture) ·
[Tech stack](#tech-stack) · [Pipeline](#training-and-evaluation-pipeline) · [ML methodology](#ml-methodology) ·
[Data](#data) · [Real vs simulated](#what-is-real-and-what-is-simulated) · [Features](#storefront-features) ·
[Evaluation](#evaluation) · [Screenshots](#screenshots) · [Run it](#run-it-locally) · [API](#api) ·
[Deployment](#deployment) · [Repository](#repository-structure) · [Limitations](#limitations) ·
[Future work](#future-improvements) · [Licence](#attribution-and-licence)

## The problem

On quick-commerce apps, search decides what lands in the basket. It works under constraints ordinary
e-commerce search can ignore:

- the shopper can only buy what one dark store holds, and stock changes by the minute;
- queries are short, transliterated and misspelt (`pyaaz`, `doodh`, `mlik`, `atta 5kg`);
- click logs are biased, because people click what is shown first, so naive learning-to-rank learns the
  old ranking's mistakes.

## What it does

- **Query understanding:** spelling correction, a Hinglish lexicon with romanisation variants, pack sizes
  (`1kg` → 1,000 g), brands and stems.
- **Hybrid retrieval:** BM25F, a dense encoder with an IVF index, and a category channel, fused with
  reciprocal-rank fusion.
- **Ranking:** a from-scratch LambdaMART trained on simulated clicks with inverse-propensity weights, with
  per-shopper personalisation features.
- **Availability:** in-stock items come first; out-of-stock exact matches are listed separately with in-stock
  substitutes.
- **Real-data track:** BM25 + two-tower/FAISS retrieval over 1,215,854 Amazon ESCI products, re-ranked by
  LightGBM LambdaMART.
- **Serving:** a FastAPI service (JWT scopes, rate limits, candidate cache, inventory events, latency-budget
  fallbacks, Prometheus metrics), built and tested in Docker by CI but **not publicly deployed**.
- **Demo storefront:** a Streamlit app where every search runs the real models over simulated stores: cart,
  checkout, orders, tracking, wishlist, collections, and an "Ask" assistant.
- **Shopping assistant:** a deterministic rule-based planner (no LLM) that calls typed tools over the same
  search, inventory and cart. It changes the cart only after the shopper confirms a specific proposal.

## Architecture

```mermaid
flowchart LR
  subgraph Query
    Q["query: 'pyaaz 1kg'"] --> QU["Query understanding<br/>normalise · size · SymSpell<br/>Hinglish lexicon · brands"]
  end
  QU --> R1["BM25F<br/>top 150"]
  QU --> R2["dense encoder + IVF<br/>top 150"]
  QU --> R3["category channel<br/>top 60"]
  R1 & R2 & R3 --> F["RRF fusion (k = 60)"]
  INV["per-store stock"] --> S
  F --> S["in-stock first"]
  S --> L["30 features →<br/>LambdaMART (IPW clicks)"]
  L --> B["stock policy +<br/>in-stock substitutes"]
  B --> OUT["results"]
```

```mermaid
flowchart TB
  subgraph Clients
    UI["Streamlit storefront<br/>(public demo)"]
    API["FastAPI service<br/>(Docker, CI-tested, not public)"]
  end
  UI --> SHOP["Shop layer<br/>quickrank/storefront"]
  API --> SHOP
  API --> ENG
  SHOP --> ENG["Dark-store engine<br/>quickrank/engine.py"]
  SHOP --> CAT["Amazon catalogue engine<br/>BM25 + FAISS → LightGBM"]
  SHOP --> AST["Assistant<br/>rule planner → typed tools → grounding check"]
  AST --> SHOP
  REL[("GitHub Release artifacts-v2<br/>models + indexes, sha256-pinned")] --> ENG
  REL --> CAT
```

Component details, from BM25 to the confirmation token: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/DESIGN.md](docs/DESIGN.md).

## Tech stack

| Area | Used |
|---|---|
| Language | Python 3.13 |
| Retrieval | own BM25F and vectorised BM25, FAISS (IVF), reciprocal-rank fusion |
| Models | dense encoders (NumPy for the dark store; PyTorch two-tower for the catalogue, run in NumPy in the demo); own LambdaMART; LightGBM LambdaMART |
| Text | SymSpell-style spelling correction, curated Hinglish lexicon, romanisation variants |
| Data | NumPy, pandas, PyArrow, SciPy, scikit-learn |
| Service | FastAPI, Starlette, Pydantic, uvicorn, PyJWT, Redis (optional cache), SQLite, Prometheus client |
| Demo | Streamlit with a custom HTML/CSS/JS storefront component |
| Testing | pytest (567 tests), ruff, Playwright + headless Chrome |
| CI/CD | GitHub Actions, Docker, GitHub Container Registry, GitHub Releases for model artifacts |

## Training and evaluation pipeline

```mermaid
flowchart LR
  subgraph Simulated dark store
    SIM["World simulator<br/>3,355 SKUs · 24 stores · 4,000 shoppers"] --> LOG["84,000 search sessions<br/>position-biased clicks"]
    LOG --> PROP["propensity estimate<br/>(randomised searches)"]
    LOG --> TT["two-tower training"]
    PROP & TT --> LTR["LambdaMART + IPW"]
    LTR --> EVAL1["held-out days 24–29<br/>NDCG vs hidden truth"]
  end
  subgraph Real data
    ESCI["Amazon ESCI parquet<br/>(checksummed)"] --> RANK["re-ranking: LightGBM<br/>cross-fitted two-tower features"]
    ESCI --> RET["retrieval encoder +<br/>BM25 + FAISS IVF"]
    RANK & RET --> E2E["end-to-end over<br/>1.2M products"]
  end
  EVAL1 & E2E --> PKG["package + sha256<br/>→ GitHub Release"]
```

The `artifacts.yml` workflow (manual) rebuilds everything from raw data and publishes a release. Serving
never trains; it downloads a pinned release and verifies its checksum.

## ML methodology

| Stage | How | File |
|---|---|---|
| Query understanding | normalise and extract size → join split compounds → romanisation variants for unknown tokens → SymSpell → longest-match Hinglish lexicon → brands → stems | `quickrank/text/` |
| Lexical retrieval | BM25F over title, brand, type and category fields | `quickrank/retrieval/` |
| Dense retrieval | dark store: TF-IDF over character n-grams, projected by an SVD-initialised matrix fine-tuned on clicks (NumPy), IVF with 48 lists, nprobe 8. Catalogue: PyTorch two-tower over hashed word and character n-grams, FAISS IVF with 4,096 lists, nprobe 32 | `quickrank/retrieval/dense.py`, `quickrank/models/` |
| Fusion | reciprocal-rank fusion, k = 60 | `quickrank/retrieval/` |
| Ranking (simulated store) | own LambdaMART on 30 features (query, product, match, personalisation); labels skip 0 / click 1 / purchase 2 | `quickrank/ranking/` |
| Position bias | click propensities estimated from randomised searches; inverse-propensity weights 1/max(p, 0.1) | `quickrank/ranking/` |
| Ranking (real data) | LightGBM LambdaMART; two-tower features cross-fitted out-of-fold (3 folds) to stop stacking leakage | `quickrank/esci/ranking.py` |
| Availability | stock applied after scoring; substitutes of the same product type scored by embedding similarity minus pack-size and price penalties | `quickrank/engine.py` |
| Fallbacks | if ranking would exceed the latency budget or fails, first-stage order is served and the response says so | `quickrank/engine.py` |

Findings that changed the design (details in [docs/DESIGN.md](docs/DESIGN.md)):

1. **Stacking leakage.** The first real-data run showed the two-tower feature *lowering* test NDCG (0.8218 with
   it, 0.8383 without), because the encoder had been trained on the ranker's own training queries.
   Cross-fitted features fixed it (0.8448).
2. **One encoder can't do both jobs.** The re-ranking encoder added nothing to full-corpus retrieval; a separate
   retrieval encoder, trained on more queries with in-batch negatives, gave +0.039 Recall@100.
3. **The from-scratch LambdaMART matches LightGBM** on identical features (0.8442 vs 0.8448, p = 0.27), so it
   is used where the pairwise inverse-propensity objective is needed.
4. **Profiling beat guessing.** Catalogue latency fell from 33.5 ms to 7.7 ms p50 once profiling showed that
   Arrow-backed pandas row access, not search, was the cost.

## Data

| Dataset | What | Used for |
|---|---|---|
| [Amazon Shopping Queries (ESCI)](https://github.com/amazon-science/esci-data), US | 1,215,854 products and human relevance labels (Exact, Substitute, Complement, Irrelevant) | re-ranking and retrieval evaluation; the catalogue search in the demo |
| Simulated dark-store world (`quickrank/data/simulator.py`, seed 7) | 3,355 SKUs, 66 product types, 192 invented brands, 24 stores, 4,000 shoppers, 30 days × 2,800 sessions | stock, personalisation and position-bias experiments; the demo store |

The ESCI data has no prices, images, stock or users, so stock-aware and click-based effects can only be
tested in the simulator. The simulator splits days 0–9 for representation learning, 10–21 for training,
22–23 for validation and 24–29 for testing.

## What is real and what is simulated

| Real | Simulated |
|---|---|
| Amazon ESCI products, queries and human relevance labels | every dark-store product, brand, price and image (drawn icons) |
| all models, indexes and rankings computed in the demo | stock levels per store, stores and the delivery-time promise |
| evaluation numbers in `artifacts/` and `docs/EVALUATION.md` | shoppers, their purchase history and the click logs |
| latency and memory measurements, with the machine they were measured on | coupons (WELCOME50, SAVE10, FRESH15), delivery fee, slots and addresses |
| | orders and order tracking; nothing is ordered, paid for or delivered |

The demo labels simulated elements as simulated on the page ("simulated", "SIMULATED STORE",
"(simulated offer)", "tracking is simulated").

## Storefront features

| Area | Features |
|---|---|
| Search | typo and Hinglish handling, pack sizes, filters (veg, price band, category, brand), sorting, in-stock substitutes, a notice when no product matches the query words, suggestions, recent searches |
| Browse | categories, collections, product pages with other pack sizes, bestsellers and personalised shelves |
| Commerce (demo) | cart with per-visitor stock, wishlist, checkout with demo addresses, express or hourly slots, simulated coupons, orders, simulated tracking, cancel and reorder |
| Assistant ("Ask") | baskets within a budget, recipe ingredients, diet statements (vegetarian, no eggs), order status, reorder and wishlist proposals; every cart change needs a Yes on that proposal |
| Persistence | the visit (cart, orders, wishlist) is saved in the browser's localStorage and validated on restore |
| How it works | a page explaining both engines and the measured results |

## Evaluation

All numbers come from committed reports (`artifacts/`, `docs/EVALUATION.md`, `docs/ASSISTANT_EVAL.md`).
Confidence intervals are 95% bootstrap intervals.

| What | Result | Data | Caveat |
|---|---|---|---|
| ESCI re-ranking (8,956 test queries) | **0.8448 NDCG** (research ranker); BM25 0.8210 | real, human labels | the published leaders (0.90+) use large pretrained transformers |
| Served catalogue ranker (10 features) | 0.8379 NDCG (0.8349–0.8406) | real, human labels | lighter feature set than the research ranker |
| Retrieval over 1.2M products | hybrid Recall@100 **0.4945** vs BM25 0.4554; 5.05 ms p50 | real, human labels | measured on the 2-vCPU build runner |
| End to end: retrieve + re-rank (2,000 queries) | NDCG@10 0.1961 → **0.2357** (+0.0396, CI +0.031 to +0.049) | real, human labels | unjudged products count as irrelevant, so absolute values are low |
| Dark-store ranking (5,000 held-out searches) | NDCG@10 **0.8228** vs 0.5097 for stock-blind BM25; 0% vs 31.1% out of stock in the top 10 | simulated | validates the method, not real-world effect sizes |
| Position-bias correction | +0.0098 NDCG@10 over naive clicks | simulated | depends on the simulator's click model |
| Personalisation | +0.0023 NDCG@10 | simulated | small; reported as a negative result |
| Romanisation variants | +0.0045 NDCG@10 (CI +0.0029 to +0.0063) | simulated | |
| Serving latency (HTTP, one worker, 2 vCPU) | dark store 1.30 ms p50, 574 req/s at concurrency 1; catalogue 8.44 ms p50, ~113 req/s | measured | benchmark machine, not the Streamlit host |
| Assistant, final blind set (50 conversations, run once) | 31/50 fully correct, 0 cart changes without confirmation, 0 diet violations, 23 quantity or pack-size errors | simulated store | rule-based planner; 19 of 50 new conversations had at least one mistake |

![Simulator results](docs/figures/sim_ranking.png)

Full tables and ablations: [docs/EVALUATION.md](docs/EVALUATION.md). Assistant evaluation:
[docs/ASSISTANT_EVAL.md](docs/ASSISTANT_EVAL.md).

## Screenshots

Real screenshots of the demo, captured with `scripts/capture_screenshots.py` from a local run of the same code
(the stores, stock, prices and orders in them are simulated).

| Hinglish search: "pyaaz 1kg" → onion, 1 kg | Out-of-stock match with in-stock substitutes |
|---|---|
| ![search](docs/screenshots/search_hinglish_desktop.png) | ![substitutes](docs/screenshots/search_substitutes_desktop.png) |
| **Product page with other pack sizes** | **Real Amazon catalogue results (ESCI)** |
| ![product](docs/screenshots/product_desktop.png) | ![amazon](docs/screenshots/search_amazon_catalogue_desktop.png) |
| **Demo checkout with a simulated coupon** | **Simulated order tracking** |
| ![checkout](docs/screenshots/checkout_desktop.png) | ![tracking](docs/screenshots/order_tracking_desktop.png) |
| **Assistant proposal waiting for Yes** | **How it works page** |
| ![assistant](docs/screenshots/assistant_desktop.png) | ![how it works](docs/screenshots/how_it_works_desktop.png) |

Mobile (390 px):

| Home | Search | Checkout | Assistant |
|---|---|---|---|
| ![](docs/screenshots/home_mobile.png) | ![](docs/screenshots/search_hinglish_mobile.png) | ![](docs/screenshots/checkout_mobile.png) | ![](docs/screenshots/assistant_mobile.png) |

A 2–3 minute walkthrough script for a screen recording: [docs/DEMO_WALKTHROUGH.md](docs/DEMO_WALKTHROUGH.md).

## Run it locally

**Demo storefront** (no PyTorch; downloads the 1.3 GB `artifacts-v2` release on first start and checks its
sha256):

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py      # http://localhost:8501
```
`QR_DEMO_DATA` sets where the release is cached (default `~/.cache/quickrank/artifacts-v2`).

**Tests and the API** (builds a small simulated world, so no download is needed):

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
grep -v '^torch' requirements-dev.txt | pip install -r /dev/stdin
make lint && make test                    # ruff; 567 tests, about 3–4 minutes
python -m quickrank.pipeline --out artifacts/quickcommerce --quick   # small world in ~2 minutes
export QR_JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
make serve                                # http://localhost:8000, OpenAPI docs at /docs
```

- Everything from raw data (needs the two ESCI parquet files in `data/esci_raw`): `make artifacts`, about
  2 hours on 2 vCPU.
- Docker: `docker build -t quickrank . && docker run -p 7860:7860 -e QR_JWT_SECRET=... quickrank`. The image
  bakes in the release.

Main environment variables (`quickrank/serving/app.py`):

| Variable | Default | Meaning |
|---|---|---|
| `QR_JWT_SECRET` | random per process (with a warning) | HS256 signing key for tokens |
| `QR_ARTIFACTS` | `artifacts` | dark-store model bundle (`make serve` sets `artifacts/quickcommerce`) |
| `QR_CATALOG_ARTIFACTS` | unset (catalogue search returns 404) | Amazon catalogue bundle (`make serve` sets `artifacts/catalog`) |
| `QR_MODEL` | `ltr_clicks_ipw` | which trained ranker serves |
| `QR_REDIS_URL` | unset (in-process cache only) | optional shared candidate cache |
| `QR_LATENCY_BUDGET_MS` | 80 | budget before ranking is skipped |
| `QR_CACHE_TTL_S` | 300 | candidate cache lifetime |
| `QR_RATE_PER_S`, `QR_RATE_BURST` | 20, 40 | per-client rate limit |
| `QR_DEMO` | 1 | enables `/v1/demo/token` and the demo UI |
| `QR_TRUSTED_PROXIES` | unset | proxies whose `X-Forwarded-For` is trusted |
| `QR_LLM_PROVIDER` | unset (off) | optional LLM planner for the assistant; never enabled or evaluated here |

## API

The FastAPI service runs locally or in Docker; it is **not publicly hosted**. Full contract:
[docs/API.md](docs/API.md).

| Endpoint | Scope | Purpose |
|---|---|---|
| `POST /v1/auth/token`, `POST /v1/demo/token` | – | client-credentials token; rate-limited demo token |
| `GET /v1/search` | `search:read` | dark-store search (`q`, `store_id`, `limit`, `ranker`, `debug`) |
| `GET /v1/products/{id}/substitutes` | `search:read` | in-stock alternatives |
| `POST /v1/inventory/events` | `inventory:write` | stock updates, idempotent, write-behind to SQLite |
| `GET /v1/catalog/search` | `search:read` | Amazon ESCI catalogue search |
| `/v1/assistant/*` | `search:read` | assistant conversations, messages, cart, tool list |
| `GET /healthz`, `/readyz`, `/metrics`, `/v1/meta` | – | liveness, readiness, Prometheus, demo metadata |

```bash
API=http://localhost:8000
TOKEN=$(curl -s -X POST $API/v1/demo/token -H 'content-type: application/json' \
        -d '{"persona": "regular"}' | jq -r .access_token)
curl -s "$API/v1/search?q=doodh%201%20litre&store_id=3&limit=5&debug=true" \
     -H "authorization: Bearer $TOKEN" | jq '.query_understanding, .results[0], .timings_ms'
curl -s "$API/v1/catalog/search?q=wireless%20earbuds%20for%20running&k=5" \
     -H "authorization: Bearer $TOKEN" | jq '.results[].title'
```

## Deployment

```mermaid
flowchart LR
  PUSH["push to main"] --> CI["ci.yml"]
  CI --> T["test: ruff · pytest · catalogue validation"]
  CI --> D["demo: release download · smoke test ·<br/>browser tests at 1280 and 375 px"]
  CI --> DK["docker: build · smoke · restart · push to ghcr.io"]
  CI --> AZ["deploy (Azure): skipped, no secrets"]
  PUSH --> SC["Streamlit Community Cloud<br/>redeploys demo/streamlit_app.py"]
  REL[("artifacts-v2 release")] --> SC
  MAN["artifacts.yml (manual)"] --> REL
```

| Piece | State |
|---|---|
| Streamlit demo | live on Streamlit Community Cloud, deployed from `main` |
| Model release | `artifacts-v2`: `quickrank-artifacts.tar.gz`, 1,318,098,891 bytes, sha256 `42f05385…b803` |
| Docker image | built and smoke-tested on every push; pushed to `ghcr.io/dharmpreetgithub/quickrank` |
| FastAPI service | not publicly deployed: free hosts without a payment card don't have the ~3.7 GB of memory it needs |
| Hugging Face Spaces | abandoned (Docker Spaces need a paid plan); `deploy/huggingface/` is kept for reference |
| Azure Container Apps | job present but dormant; the student sign-up did not go through |

Details: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), [docs/DEMO.md](docs/DEMO.md).

## Repository structure

```
quickrank/
  text/            normalisation, SymSpell, Hinglish lexicon, query understanding
  retrieval/       BM25F, vectorised BM25 (1M+ docs), FAISS IVF, hybrid RRF
  models/          PyTorch two-tower encoder
  ranking/         features, LambdaMART (from scratch), propensity estimation, metrics
  personalization/ shopper profiles from simulated history
  data/            dark-store world simulator, click model, pack pricing, catalogue checks
  esci/            real-data track: data prep, ranking, retrieval encoder, serving build
  storefront/      shop logic shared by the demo, API and assistant: pages, cart, stock, orders, coupons
  assistant/       understanding, rule planner, tools, grounding check, optional LLM planner, benchmarks
  recommend/       co-purchase recommender (evaluated, not shipped)
  serving/         FastAPI app, catalogue engine, auth, cache, inventory stream, metrics
  storage/         SQLite schema and access
  engine.py        query → retrieval → features → model → business rules
  pipeline.py      simulator training pipeline       evaluate.py   held-out evaluation
demo/              Streamlit app, storefront HTML/CSS/JS, release download with checksum
scripts/           benchmarks, smoke and browser tests, catalogue validation, screenshot capture
tests/             pytest suite
artifacts/         the evaluation reports the numbers come from (models are release assets)
docs/              architecture, design, evaluation, API, deployment, demo, assistant, audit, roadmap
.github/workflows/ ci.yml (test, demo, docker, deploy jobs) · artifacts.yml (manual rebuild and release)
```

## Limitations

- Stock, personalisation and position-bias effects come from simulated shoppers. They show that the methods
  work under known assumptions, not how large the effects would be on real traffic.
- No pretrained language models were used; a cross-encoder for the top results is the clearest gap to the
  ESCI leaders.
- The simulated catalogue in `artifacts-v2` has a pack-pricing units bug in 80 of 3,355 SKUs (for example
  "Apple 1 kg" priced in the thousands). It is fixed in the simulator code with tests and a catalogue
  validator; a retrained `artifacts-v3` candidate shows no ranking regression (0.8232 vs 0.8228) but is not
  published, so the demo still serves v2. Details: [docs/CATALOG_VALIDATION.md](docs/CATALOG_VALIDATION.md).
- The assistant is rule-based. On the final blind set it got 31 of 50 new conversations fully right; most
  mistakes are quantities and pack sizes. It made 0 cart changes without confirmation on that set.
- The demo runs one process with in-memory stock; a visit is kept only in the visitor's browser.
- The FastAPI service has no public deployment, so its numbers are from CI and local benchmarks.

## Future improvements

- A cross-encoder re-ranker for the top 20 results on the catalogue track.
- Publish the corrected-pricing `artifacts-v3` release once it is reviewed.
- Better quantity and pack-size understanding in the assistant, then an evaluated LLM planner behind the
  same tools and confirmation rule.
- HNSW for the catalogue index (it measured higher recall than the IVF index currently served).
- A shared stock store (Redis or a database) for running more than one worker.

## Attribution and licence

- Amazon Shopping Queries Dataset: Reddy et al., 2022, "Shopping Queries Dataset: A Large-Scale ESCI
  Benchmark for Improving Product Search", [amazon-science/esci-data](https://github.com/amazon-science/esci-data),
  Apache-2.0. Product titles in the demo's catalogue results come from this dataset.
- Product icons in the demo store are drawn for this project; brand names in the simulated store are invented.
- Open-source libraries are used under their own licences (see `requirements.txt`).
- This repository has no licence file, so its code is not licensed for reuse by default.
