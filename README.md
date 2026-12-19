# QuickRank — real-time, personalised, stock-aware product search for quick commerce

QuickRank is the search-and-ranking system behind a 10-minute grocery app's search bar
(the Blinkit / Zepto / Instamart problem). A shopper types `pyaaz 1kg`, `doodh`, `mlik` or `sabzi`,
and gets back products that match what they meant, **that their dark store has in stock right now**,
in the brands they usually buy. It answers in about a millisecond of compute.

It is a complete system, not a notebook: query understanding → hybrid retrieval → learning-to-rank trained
on biased click logs → business rules → an authenticated, cached, observable HTTP service with a
real-time inventory stream, tests, benchmarks and reproducible evaluation.

> **About the data.** All ranking-quality numbers come from a seeded **simulated** quick-commerce world
> (catalog, 24 dark stores, 4,000 users, 84,000 searches, position-biased clicks), because no public dataset
> has stock, users and clicks together. The simulator's hidden ground truth is never visible to any model
> (see [design §2](docs/DESIGN.md#2-why-a-simulator-and-how-it-is-kept-honest)). Latency numbers are real
> measurements on a 2-vCPU machine. An adapter for Amazon's human-labelled
> [ESCI dataset](https://github.com/amazon-science/esci-data) is included for evaluating on real queries
> (`python -m quickrank.data.esci --dir <download>`); it has not been run on the full dataset here.

## Results

Held-out days 24-29, 5,000 searches, NDCG@10 against full-catalog ground truth, 95% bootstrap CIs
(`artifacts/eval_report.md`, produced by `python -m quickrank.evaluate`):

| System | NDCG@10 | MRR@10 | Out-of-stock in top 10 |
|---|---|---|---|
| v0: BM25F + sales, synonym list only (old production) | 0.510 | 0.712 | 31.1% |
| Hybrid retrieval (BM25F + two-tower + RRF), stock-blind | 0.537 | 0.781 | 35.3% |
| v1: query understanding + hybrid RRF + stock filter | 0.793 | 0.965 | 0% |
| LambdaMART on raw clicks (naive) | 0.813 | 0.981 | 0% |
| **QuickRank: unbiased (IPW) LambdaMART + personalisation + stock rule** | **0.823** (0.818-0.828) | **0.988** | **0%** |
| LambdaMART on *true* labels (ceiling, not deployable) | 0.869 | 0.990 | 0% |

Paired bootstrap, all p < 0.001: QuickRank vs v0 **+0.313**; vs the strong v1 baseline **+0.029**;
IPW vs naive clicks **+0.010**; personalisation features **+0.002** (small but significant; see
[limitations](#limitations)).

![NDCG vs baselines](docs/figures/ndcg_vs_baselines.png)

Where the gains come from, by how the query was typed:

| Query form | n | v0 | v1 | QuickRank |
|---|---|---|---|---|
| Unseen Hinglish spelling (`pyaaz`, `dudh`) | 399 | 0.106 | 0.693 | 0.699 |
| Typo (`mlik`, `tomato kettchup`) | 487 | 0.180 | 0.783 | 0.787 |
| Pack size (`milk 1 litre`) | 335 | 0.445 | 0.620 | **0.826** |
| Brand + type | 662 | 0.717 | 0.906 | **0.964** |
| Category (`sabzi`, `snacks`) | 279 | 0.287 | 0.506 | **0.575** |

Other measured results:
- **Position bias, estimated by intervention:** from 2,960 searches with a shuffled top-10, the fitted
  examination curve is k^-0.998 (the simulator uses k^-1.0).
- **Two-tower fine-tuning** on 37,786 (query, click) pairs: dense-only NDCG 0.473 → 0.529 over the untuned LSA encoder.
- **Latency** (one uvicorn worker, Redis L2 cache, load generator on the same 2 vCPUs, 15 s per level, 0 errors):

  | Concurrency | p50 | p99 | Throughput |
  |---|---|---|---|
  | 1 | 1.18 ms | 5.2 ms | 676 req/s |
  | 8 | 14.5 ms | 30.1 ms | 536 req/s |
  | 32 | 61.8 ms | 95.1 ms | 519 req/s |

  In-process compute per search: p50 0.87 ms, p99 1.24 ms (QU 0.02 ms, retrieval 0.62 ms, features 0.12 ms, model 0.09 ms).
  Profiling found per-request pandas row access in response building. Pre-rendering product rows raised
  single-client throughput from 272 to 676 req/s.
- **ANN:** IVF on the 3.4k catalog reaches recall@100 0.994 at nprobe=8. On a synthetic 200k-vector set,
  nprobe=32 gives recall 0.80 at 0.78 ms vs 5.7 ms for exact search.

## Architecture

```mermaid
flowchart LR
  subgraph Online["Online: ASGI service"]
    A[GET /v1/search] --> M[Middleware<br/>request-id · JSON logs · metrics]
    M --> AU[JWT + scopes<br/>token-bucket limit]
    AU --> QU[Query understanding<br/>normalise · SymSpell · Hinglish lexicon<br/>size/brand parsing]
    QU --> C{Candidate cache<br/>L1 LRU → L2 Redis<br/>circuit breaker}
    C -- miss --> R[Hybrid retrieval<br/>BM25F · two-tower+IVF · category<br/>→ RRF top-200]
    R --> C
    C --> S[Stock mask<br/>in-memory matrix]
    S --> F[Features<br/>30 · shared with training]
    F --> L[LambdaMART<br/>compiled forest · latency budget]
    L --> B[Stock rule + substitutes]
    B --> OUT[JSON response]
    B -. async .-> SL[(search log<br/>write-behind)]
    INV[POST /v1/inventory/events] --> MEM[apply to memory] --> S
    MEM -. async, idempotent .-> DB[(SQLite / Postgres schema)]
  end
  subgraph Offline["Offline: python -m quickrank.pipeline"]
    SIM[Simulator<br/>hidden truth] --> V0[v0 logs<br/>days 0-9]
    V0 --> QC[Query classifier]
    V0 --> TT[Two-tower encoder]
    V0 --> PR[Propensity from<br/>randomised slice]
    TT --> V1[v1 logs<br/>days 10-23]
    V1 --> FR[Point-in-time<br/>feature replay]
    PR --> FR --> LM[IPW LambdaMART<br/>+ ablations]
    LM --> REG[(model registry)]
  end
  REG --> L
```

Request walk-through for `GET /v1/search?q=pyaaz 1kg&store_id=4`:
1. `pyaaz` is not in the lexicon. SymSpell corrects it to `pyaz` (edit distance 1), the lexicon rewrites that to
   `onion`, and `1kg` is parsed as 1000 g.
2. The candidate cache is keyed on the normalised query (`onion|1000.0g`), not on store or user, so one entry
   serves every dark store and a stock change never invalidates it.
3. The stock mask for store 4 moves in-stock candidates to the front. The top 60 are scored (features include
   size match, query-classifier type probability, debiased CTR, user brand affinity).
4. Out-of-stock exact matches are returned separately with in-stock substitutes.

## What is implemented from scratch, and why

No deep-learning framework, LightGBM or Redis client is available in the build environment, so these are hand-written
and unit-tested. Each is a known industry technique, built here so its internals can be explained in an interview:

| Component | File | Notes |
|---|---|---|
| LambdaMART (Newton-boosted, NDCG@k lambdas, IPW pair weights) | `ranking/lambdamart.py` | vectorised [Q,L,L] lambdas; compiled-forest inference |
| Unbiased LTR + propensity estimation | `ranking/propensity.py`, `pipeline.py` | randomised-slice intervention, clipped IPS |
| BM25F | `retrieval/bm25.py` | precomputed saturated matrix |
| Two-tower contrastive encoder | `retrieval/dense.py` | analytic gradients, finite-difference tested |
| IVF ANN index | `retrieval/dense.py` | k-means coarse quantiser |
| SymSpell spell correction | `text/spell.py` | symmetric deletes + Damerau-Levenshtein |
| Redis RESP2 client | `serving/resp.py` | tested against a real redis-server |
| Prometheus exposition | `serving/observability.py` | counters, gauges, histograms |

Stack: Python 3.13, NumPy, SciPy, scikit-learn (CART split finder, LSA, logistic regression), pandas,
Starlette + uvicorn (ASGI; FastAPI is a layer over Starlette), pydantic, PyJWT, SQLite (WAL), Redis, Docker.

## Repository layout

```
quickrank/
  data/          simulator.py (world, sessions, click model) · catalog_spec.py · esci.py (real-data adapter)
  text/          normalize.py · spell.py · query_understanding.py
  retrieval/     bm25.py · dense.py (two-tower, IVF) · hybrid.py (RRF)
  ranking/       features.py · lambdamart.py · propensity.py · query_classifier.py · metrics.py
  personalization/profiles.py   point-in-time behaviour stats (COEC CTR, user brand affinity)
  storage/       schema.sql · db.py
  serving/       app.py · auth.py · cache.py · resp.py · inventory.py · ratelimit.py · observability.py
  engine.py      QU → retrieval → features → model → business rules (shared offline/online)
  pipeline.py    simulate → log → learn → train → register
  evaluate.py    held-out evaluation, baselines, ablations, bootstrap significance
scripts/         benchmark.py · make_figures.py · create_client.py
tests/           37 tests: unit, gradient checks, real-Redis, end-to-end API
docs/            DESIGN.md · figures/
```

## Run it

```bash
pip install -r requirements-dev.txt
make train        # ~18 min on 2 vCPU: writes artifacts/ (DB, models, reports)
make evaluate     # artifacts/eval_report.{json,md}
make test         # 37 tests, ~2 min
export QR_JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(40))")
python scripts/create_client.py --client app --scopes search:read --user 42
make serve
curl -s -X POST localhost:8000/v1/auth/token -H 'content-type: application/json' \
     -d '{"client_id":"app","client_secret":"<printed secret>"}'
curl -s "localhost:8000/v1/search?q=doodh%201l&store_id=3&debug=true" -H "authorization: Bearer <token>"
```

With Docker: `QR_JWT_SECRET=... docker compose up --build` (trains into a volume, then starts API + Redis).
The Dockerfile and compose file are written but were **not built** in the development environment, which had no Docker daemon.

## API

| Method | Path | Scope | Purpose |
|---|---|---|---|
| POST | `/v1/auth/token` | — | client credentials → 15-min JWT |
| GET | `/v1/search?q&store_id&limit&debug` | `search:read` | ranked in-stock results, query interpretation, OOS matches + substitutes |
| GET | `/v1/products/{id}/substitutes?store_id` | `search:read` | in-stock alternatives |
| POST | `/v1/inventory/events` | `inventory:write` | batched stock updates, idempotency keys, 202 |
| GET | `/healthz` `/readyz` `/metrics` | — | liveness, readiness (DB, model, Redis breaker), Prometheus |

Degradation: over-budget ranking → first-stage order (`"degraded": "ranking_skipped_budget"`); Redis outage →
circuit breaker, L1-only; full inventory queue → 503 + `Retry-After`. Details in [docs/DESIGN.md](docs/DESIGN.md).

## Limitations

- Ranking quality is measured on simulated users. The method (counterfactual LTR, temporal splits, strong
  baselines, ceiling model) transfers; the absolute numbers do not. A real launch needs interleaving or A/B tests.
- Personalisation adds only +0.002 NDCG. In this simulator a favourite brand is worth +1 gain on relevant items
  only, and users have ~15 logged purchases each. Richer signals (repeat-purchase cadence, basket context)
  are the next step.
- The dense encoder is a linear projection over char n-grams rather than a transformer (no DL framework here).
- Single process; [design §8](docs/DESIGN.md#8-scaling-out-not-built-what-would-change) lists what changes for multi-worker / multi-region.
