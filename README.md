# QuickRank

[![ci](https://github.com/dharmpreetgithub/QuickRank/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dharmpreetgithub/QuickRank/actions/workflows/ci.yml)

**Product search for 10-minute grocery delivery.** QuickRank understands how people actually type
(`pyaaz 1kg`, `doodh`, `mlik`), finds candidates with keyword and embedding search, ranks them with
LambdaMART for the individual shopper, and never shows what the shopper's dark store can't deliver right now.

The same retrieval-and-ranking stack is evaluated on **real Amazon search data** (1.2M products, human
relevance labels) and built as a FastAPI service (implemented and CI-tested in Docker, not publicly deployed) with a
public Streamlit demo: https://quickrank-wfs3g7tokmfmh7wiwxq2kp.streamlit.app. The demo is a quick-commerce
storefront (search, categories, cart, wishlist, store switching, demo checkout with slots and simulated coupons,
order history with simulated tracking, cancel and reorder, a visit that survives a reload) where every search
runs the real models; prices, stock, stores, offers and delivery are simulated and labelled so
([docs/DEMO.md](docs/DEMO.md), roadmap in [docs/ROADMAP.md](docs/ROADMAP.md)).

It also has a **grounded shopping assistant** ("breakfast for 4 under ₹300", "make it 400", "no eggs, veg only",
"add 1 milk and 1 bread", "no I meant the other one", "bread 2 kar do") that understands the request, resolves it
against the conversation (pending proposal, last request, lists shown, a standing veg preference) and carries it
out with typed tools over the same search, ranking, inventory and cart. Products and prices only come from tool
results, replies are verified against them, and the cart changes only when the shopper says yes to a specific
proposal ([docs/ASSISTANT.md](docs/ASSISTANT.md)).

| | Result | Data |
|---|---|---|
| Re-ranking real search results | **0.8448 NDCG** on 8,956 test queries (paper baseline: 0.83); +0.024 over BM25, p < 0.001 | Amazon ESCI, human labels |
| Finding candidates in 1.2M products | hybrid Recall@100 **0.4945** vs 0.4554 for BM25 (+0.039, p < 0.001), in 3.9 ms | Amazon ESCI, human labels |
| End to end: retrieve + re-rank | NDCG@10 +0.041 over retrieval order (p < 0.001); **7.7 ms p50** in-process over 1.2M products | Amazon ESCI, human labels |
| Stock-aware, debiased, personalised | NDCG@10 **0.823** vs 0.510 (stock-blind BM25), 0% out-of-stock in top 10 | simulated shoppers |
| Serving | dark-store search **1.3 ms p50**, ~500 req/s on one worker (2 vCPU) | measured |
| Shopping assistant | latest blind-written set (50 conversations, 16 on diet statements and conflicts), official first run: **0 dietary violations, 0 cart changes without a valid confirmation** (11 and 1 on `main`), 31/50 conversations fully correct (6/50 on `main`), 88.9% of requests understood, 2 wrong-product turns, 23 quantity/pack-size errors, 0 crashes; ~1 ms p50 per turn, rule planner, no LLM | blind and development sets, simulated store |

Simulated and real results are kept apart everywhere; details and confidence intervals are in
[docs/EVALUATION.md](docs/EVALUATION.md). How every component works, from BM25 to the confirmation token:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Dark-store search (simulated store, live stock) | Real Amazon catalog (1.2M products) |
|---|---|
| ![dark store](docs/figures/ui_dark_store.png) | ![catalog](docs/figures/ui_catalog.png) |

## Why this problem

On quick-commerce apps (Blinkit, Zepto, Instamart), search decides what lands in the basket, under
constraints ordinary e-commerce search can ignore:
- the shopper can only buy what one dark store holds, and stock changes by the minute;
- queries are short, transliterated and misspelt;
- click logs are biased, because people click what is shown first, so naive learning-to-rank learns the
  old ranking's mistakes.

## What it does

```mermaid
flowchart LR
  Q["query: 'pyaaz 1kg'"] --> QU["Query understanding<br/>spell fix → Hinglish rewrite → size/brand parse<br/>pyaaz→pyaz→onion, 1kg→1000 g"]
  QU --> R1[BM25F]
  QU --> R2[two-tower + FAISS]
  QU --> R3[category channel]
  R1 & R2 & R3 --> F[RRF fusion<br/>candidate cache]
  F --> S["stock mask<br/>(live, per store)"]
  S --> L[features → LambdaMART<br/>personalised, position-debiased]
  L --> B[stock rule + in-stock substitutes]
  B --> OUT[results]
  INV[inventory events] -.-> S
```

| Stage | How | Evidence |
|---|---|---|
| Query understanding | SymSpell spelling correction, curated Hinglish lexicon, pack-size and brand parsing, query-type classifier trained on clicks | unseen Hinglish spellings: NDCG@10 0.106 → 0.699 (sim) |
| Candidate retrieval | BM25 + a two-tower encoder trained *for retrieval* + FAISS IVF, fused by reciprocal-rank fusion | +0.039 Recall@100 over BM25 on 1.2M real products |
| Ranking | LightGBM LambdaMART (real data); inverse-propensity-weighted LambdaMART (click logs) | 0.8448 NDCG on ESCI; +0.010 from position-bias correction (sim) |
| Availability | stock is a hard rule after scoring; sold-out exact matches return in-stock substitutes | 31% → 0% out-of-stock in top 10 (sim) |
| Serving | FastAPI, JWT scopes, rate limits, L1/Redis candidate cache, inventory stream, latency-budget fallbacks, Prometheus | 1.3 ms p50; 0.09% fallbacks at 32 concurrent clients |

## Engineering findings worth reading

These came out of testing on real data, and each changed the design:

1. **Stacking leakage.** The first real-data run showed the two-tower feature *lowering* test NDCG (0.8218
   with it, 0.8383 without), while taking 85% of LightGBM's split gain. Cause: the encoder had been trained
   on the ranker's own training queries. Cross-fitted (out-of-fold) features fixed it, giving 0.8448 in the released build.
   [DESIGN §4](docs/DESIGN.md#4-the-leakage-bug-that-real-data-exposed)
2. **One encoder can't do both jobs.** The re-ranking encoder added nothing to full-corpus retrieval: hybrid
   Recall@100 0.455, equal to BM25. A separate encoder, trained on 6x more queries with in-batch negatives,
   gave +0.039.
3. **The from-scratch LambdaMART is verified.** On identical features it scores 0.8442 vs LightGBM's 0.8448
   (p = 0.27, not significant). LightGBM is the production ranker; the custom one remains for the pairwise
   inverse-propensity objective LightGBM doesn't expose.
4. **Profiling beats guessing.** Catalog latency fell from 33.5 ms to 7.7 ms once profiling showed that
   Arrow-backed pandas row access, not search, was the cost.
5. **Honest negatives are reported.** Personalisation adds only +0.002 NDCG (sim). HNSW measured better
   than the IVF index currently served. At K = 10 the fused list is below BM25 alone.

## Status

| Item | State | Evidence |
|---|---|---|
| Tests (139) and lint | passing | GitHub Actions `ci`; the `demo` job also drives the storefront in headless Chrome at desktop and mobile widths |
| Docker image | builds with the release baked in; boots and serves both engines | CI `docker` job: `scripts/smoke_test.py` (search, stock-aware ranking, ESCI catalog, UI, metrics), then restart and test again; pushed to `ghcr.io/dharmpreetgithub/quickrank` |
| Model release `artifacts-v2` | published | [release](https://github.com/dharmpreetgithub/QuickRank/releases/tag/artifacts-v2): `quickrank-artifacts.tar.gz`, 1,318,098,891 bytes, sha256 `42f05385…b803`, built by workflow run 50617717679 |
| Public demo (Streamlit) | **live**: https://quickrank-wfs3g7tokmfmh7wiwxq2kp.streamlit.app (deployed from `main`; reboot recovery tested 26 Dec 2026) | `demo/streamlit_app.py`: same models and full catalog, identical results to the API engine on 8,955 of 8,956 ESCI test queries, measured on the deployed app: ~0.65 GB resident after full journeys, 1.3 GB start-up peak, 3 GB container limit (docs/DEMO.md). Streamlit hosts the demo page only; the FastAPI API is not public |
| Shopping assistant | implemented in the API (`/v1/assistant/*`) and the storefront ("Ask"); deterministic planner by default, LLM planner optional (not evaluated on a real model: needs an API key) | [docs/ASSISTANT.md](docs/ASSISTANT.md), [docs/ASSISTANT_EVAL.md](docs/ASSISTANT_EVAL.md) |
| Model release `artifacts-v3` (corrected pricing) | **candidate, not published** | retrained and compared on identical sessions: NDCG@10 0.8228 → 0.8232, no regression ([docs/MODEL_COMPARISON_V3.md](docs/MODEL_COMPARISON_V3.md)) |
| FastAPI API | implemented, CI-tested in Docker, **not publicly deployed** | Hugging Face requires PRO for Docker Spaces (HTTP 402). Every no-card host is too small for its 3.7 GB, and the Azure for Students sign-up failed, so the Azure deploy job stays dormant (DEPLOYMENT.md) |

## Run it

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
grep -v '^torch' requirements-dev.txt | pip install -r /dev/stdin
make test                     # 139 tests, ~3 min (builds a small simulated world)
export QR_JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
python -m quickrank.pipeline --out artifacts/quickcommerce --quick   # small world in ~2 min
make serve                    # http://localhost:8000  (UI), /docs (OpenAPI)
```
- Everything from raw data (needs the two ESCI parquet files): `make artifacts`, ~2 h on 2 vCPU.
- Docker: `docker build -t quickrank . && docker run -p 7860:7860 quickrank`. With no artifacts present,
  the container builds a small world on first start.
- Deployment: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). Public demo: [docs/DEMO.md](docs/DEMO.md).

## Repository map

```
quickrank/
  esci/            real-data track: data prep (checksummed), ranking, retrieval, retrieval encoder, serving build
  models/          PyTorch two-tower encoder
  retrieval/       BM25F (catalog), vectorised BM25 (1M+ docs), FAISS/IVF, hybrid RRF
  ranking/         features, LambdaMART (from scratch), propensity estimation, query classifier, metrics
  text/            normalisation, SymSpell, query understanding
  data/            dark-store world simulator, click model, pack pricing, catalogue checks
  storefront/      shop logic shared by the demo, the API and the assistant: pages, cart, stores, demo orders
                   (orders.py: slots, tracking), simulated coupons (offers.py)
  assistant/       shopping assistant: tools, planners (rules, optional LLM), grounding, benchmarks
  serving/         FastAPI app, catalog engine, auth, cache (L1 + Redis), inventory stream, metrics, demo UI
  engine.py        query → retrieval → features → model → business rules (shared offline/online)
  pipeline.py      simulator: log, learn, train, register      evaluate.py   held-out simulator evaluation
artifacts/         every report the numbers above come from (models are release assets)
docs/              ARCHITECTURE · DESIGN · EVALUATION · API · DATA_MODEL · DEPLOYMENT · DEMO · ASSISTANT · INTERVIEW ·
                   MODEL_COMPARISON_V3 · CATALOG_VALIDATION · figures/
demo/              Streamlit public demo: storefront UI (storefront/), shop back end, catalog_lite engine, no PyTorch
.github/workflows  ci (lint, tests, Docker build + smoke test) · artifacts (rebuild + release) · deploy (Azure Container Apps)
```

## Limitations

- Stock, personalisation and position-bias effects come from simulated users. They validate the method,
  not real-world effect sizes.
- No pretrained language models were available in the build environment. The published ESCI leaders
  (0.90+) use large pretrained transformers; a cross-encoder for the top 20 is the clear next step.
- The simulated catalogue in release `artifacts-v2` has a pack-pricing units bug (80 of 3,355 SKUs, e.g.
  "Apple 1 kg" at Rs 16,000+). It is fixed in the simulator code with regression tests and a catalogue
  validator ([docs/CATALOG_VALIDATION.md](docs/CATALOG_VALIDATION.md)). It also flags 24 "Chicken Instant Noodles"
  marked vegetarian. A title guard (meat/fish/egg words withdraw the flag, never grant it) hides them from veg
  shoppers, and the simulator is fixed. It is a consistency check for this simulated catalogue, not a veg
  classifier: a real catalogue needs the packaged-food veg mark from supplier data ([docs/ASSISTANT.md](docs/ASSISTANT.md#vegetarian-flag)). A retrained v3 candidate scores
  NDCG@10 0.8232 vs 0.8228 on the same sessions (no regression; [docs/MODEL_COMPARISON_V3.md](docs/MODEL_COMPARISON_V3.md));
  it is not published yet, so the release metrics above are still v2's. The price features turn out to
  carry no signal in this simulator (its shoppers ignore price); the ESCI results are unaffected.
- The shopping assistant's planner is rule-based. On genuinely new conversations it fully handled about half on
  the first run; an LLM planner (implemented, off by default) is the intended fix and has not been evaluated.
- The demo runs a single worker with in-memory stock; SQLite is not durable across container restarts.
  DESIGN §8 lists what changes for multiple workers and regions.

Data: [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (Reddy et al., 2022), Apache-2.0.
