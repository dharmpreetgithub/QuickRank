# Design decisions and trade-offs

Each section states the decision, the alternatives, and the evidence. Numbers come from the reports in
`artifacts/` and are quoted in EVALUATION.md with confidence intervals.

## 1. What QuickRank is

A search-and-ranking service for quick commerce. A query has to be understood (Hinglish, typos, pack
sizes), candidates found, and the results ranked for this shopper, among products this dark store can
deliver now.

Two evidence tracks back it, and they are never mixed:

| Track | Data | Answers | Cannot answer |
|---|---|---|---|
| **Real** | Amazon Shopping Queries (ESCI), US: 1.2M products, 97k queries, human E/S/C/I labels | does the retrieval and ranking stack find and order relevant products? | stock, users, clicks: ESCI has none |
| **Simulated** | seeded dark-store world: 3,355 SKUs, 24 stores, 4,000 users, 84k searches, position-biased clicks | do stock rules, position-bias correction and personalisation work under known assumptions? | real-traffic magnitude of any effect |

The service runs both engines. The quick-commerce engine is the product. The catalog engine shows the
same retrieval and ranking ideas at 1.2M-product scale on real data.

## 2. Libraries vs. from-scratch

v1 was written without package access, so several pieces were hand-built. v2 keeps custom code only where
it earns its place.

| Component | v2 choice | Why |
|---|---|---|
| Production ranker (real data) | **LightGBM** `lambdarank` | standard, fast, well-tested; native query groups and custom label gains |
| From-scratch LambdaMART | kept, **as a cross-check** and for the simulator | the sim ranker needs pairwise inverse-propensity weights, which LightGBM's lambdarank does not expose per pair. On ESCI the two score 0.8442 vs 0.8449 NDCG (p = 0.15), which validates the implementation |
| ANN | **FAISS** (IVF, HNSW, exact) | replaces the v1 hand-written IVF |
| Dense encoder | **PyTorch** two-tower | real training loop, sparse embeddings, early stopping |
| BM25 | custom on scikit-learn `CountVectorizer` | needs both corpus search and *pairwise* scoring for LTR features; tokenisation runs in C; checked against a brute-force reference in tests |
| Redis | **redis-py** (asyncio) | replaces the v1 RESP client |
| Metrics | **prometheus_client** | replaces the v1 hand-written exposition |
| API | **FastAPI** | validation and OpenAPI from the same pydantic models |
| Spell correction | custom SymSpell (80 lines) | small, domain vocabulary, deterministic, tested |

## 3. Real-data protocol (ESCI)

- **Splits.** Official US Task 1 split. Validation is 10% of official-train queries, selected by hashing the
  query id, so it is query-disjoint and deterministic. The official test split (8,956 queries) is scored once.
- **Metric.** Official KDD Cup 2022 Task 1 NDCG (gains E = 1, S = 0.1, C = 0.01, I = 0, over the whole judged
  list). NDCG@10, MRR@10, P@5 and Recall@10 are also reported. All have 95% bootstrap CIs over queries and
  paired bootstrap tests.
- **Unsupervised corpus statistics** (BM25 idf) are fitted on product text only, as a production index is.
- **Retrieval encoder data** comes from the large-version train split. Every query in the official test
  split (one overlaps by text) and every validation query is removed before training.

## 4. The leakage bug that real data exposed

The first ESCI run had LightGBM *with* the two-tower feature scoring 0.8218, against 0.8383 without it.
The dense feature took 85% of split gain, and the ranker early-stopped after 4-7 trees.

**Cause: stacking leakage.** The encoder had been trained on the same training queries. On those pairs its
cosine was memorised, so the ranker learned to trust it far more than it deserves on unseen queries.

**Fix: cross-fitting.** Training-pair dense features come from three encoders, each trained on the other
two folds. Validation, test and serving use the encoder trained on all training queries.

| | Test NDCG |
|---|---|
| in-sample dense features (leaky) | 0.8227 |
| cross-fitted dense features | **0.8448** (+0.022, p < 0.001) |
| no dense features | 0.8383 |

The same rule applies to the deployed ranker: `build_serving.py` trains on the persisted out-of-fold scores.
Without real labels this bug would have stayed invisible. The simulator never exposed it because there the
encoder trained on a different time window.

## 5. Retrieval: two encoders, because the jobs differ

The re-ranking encoder separates ~20 near-duplicate candidates per query (its hard negatives come from the
same result list). Measured on full-corpus retrieval it found only 24% of judged Exact products in its top
100, against 46% for BM25. A **separate retrieval encoder** is trained on 6x more queries (72,691 queries, 951k Exact pairs from the
large-version train split), with large-batch in-batch negatives that look like the corpus at large. It is
selected on validation Recall@100, which peaked after epoch 1 at 0.556 on a 314k-product pool.

Measured: with the re-ranking encoder, hybrid Recall@100 equals BM25's (0.455). With the retrieval encoder
it reaches 0.4945, +0.039 over BM25 (p < 0.001).

The served candidate path is BM25 top-200 ∪ FAISS IVF (nprobe 32) top-200, merged with RRF, top 100 sent to
the ranker. Exact brute force over 1.2M vectors costs ~39 ms per query. IVF at nprobe 32 returns 90% of the
exact top 100 in ~0.6 ms. HNSW (ef 256) was more accurate at similar latency but built 4.6x slower. See
EVALUATION.md §2: switching is an open, measured improvement.

**Why RRF.** BM25 and cosine scores are on different, query-dependent scales; ranks are not. Raw scores
still reach the ranker as features.

## 6. Quick-commerce ranking (simulated track)

- **Availability is a constraint, not a feature.** An item that cannot arrive in 10 minutes never outranks
  one that can. Out-of-stock exact matches come back with in-stock substitutes.
- **Position bias.** 5% of traffic has its top 10 shuffled. CTR(k)/CTR(1) under the shuffle estimates the
  examination propensity, giving a fitted exponent of 0.998 (simulator truth 1.0). Pairs are
  inverse-propensity weighted, clipped at 10.
- **Temporal protocol.** v0 logs (days 0-9) train the query classifier and the encoder. v1 logs (days 10-23)
  train the ranker, with point-in-time features. Days 24-29 are held out.
- **Newton-boosted LambdaMART.** Trees fit g/h with weight h. With plain squared error on IPW-weighted
  lambdas, heavily weighted rows became outliers and the model barely trained.

## 7. Serving architecture

```mermaid
flowchart LR
  C[client / demo UI] --> MW[ASGI middleware: request id, security headers, metrics, JSON logs]
  MW --> AUTH[JWT + scopes + token bucket]
  AUTH --> QC[/v1/search/]
  AUTH --> CAT[/v1/catalog/search/]
  AUTH --> INV[/v1/inventory/events/]
  QC --> QU[query understanding] --> CC{candidate cache: L1 LRU, L2 Redis + breaker}
  CC -- miss --> HR[BM25F + two-tower + category, RRF]
  CC --> STK[stock mask: in-memory matrix] --> RK[features + LambdaMART, latency budget] --> BR[stock rule + substitutes]
  CAT --> B2[BM25 1.2M] & D2[FAISS IVF] --> F2[RRF top 100] --> L2[LightGBM]
  INV --> MEM[apply in memory] --> STK
  MEM -. write-behind, idempotent .-> DB[(SQLite / Postgres schema)]
  BR -. search log .-> DB
```

- **Cache design under live inventory.** Cached objects are retrieval candidates keyed by normalised query
  and index version. They depend on neither store nor user. Stock and personalisation are applied after the
  cache on every request, so a stock change never invalidates anything.
- **Failure handling.**

  | Failure | Behaviour |
  |---|---|
  | Redis down | breaker opens; L1 only |
  | ranking over budget | first-stage order, `degraded` set |
  | model error | RRF order |
  | DB write failure | retry with backoff, then drop and count |
  | inventory flood | bounded queue, 503 + Retry-After |
  | duplicate delivery | idempotency key (memory + UNIQUE constraint) |

- **Security.** scrypt-hashed client secrets with constant-time compare. HS256 JWT with the algorithm pinned.
  Per-endpoint scopes. Sandboxed demo tokens: stock edits allowed in the demo store only, never persisted,
  per-IP issuance limit, proxy-aware. CSP with no inline script, `nosniff`, no-referrer, and
  `frame-ancestors` limited to the Hugging Face embed (left from the original Hugging Face target; the API is not publicly deployed). Parameterised SQL. Uniform error bodies with no stack
  traces. Non-root container.
- **Pure-ASGI middleware** instead of Starlette's `BaseHTTPMiddleware`, to avoid a task per request on the
  hot path.

## 8. What changes at scale (not built)

- **Multiple workers or regions.** Inventory goes through a log (Kafka/Redpanda) that every worker consumes.
  The rate limiter moves to a Redis Lua script. SQLite becomes Postgres.
- **Catalog of 10M+ products.** IVF-PQ to fit vectors in memory (product quantisation trades a few points of
  recall for 8-16x smaller vectors), BM25 sharded by category or moved to OpenSearch/Elasticsearch.
- **Better dense models.** A pretrained transformer bi-encoder for retrieval and a cross-encoder for the top
  20. The published ESCI winners use these; this environment had no access to pretrained weights.
- **Experimentation.** Interleaving (team-draft) against the current ranker before A/B tests, with guardrails
  on p99 latency and out-of-stock clicks.

## 9. Known limitations

- Stock, personalisation and position-bias results come from simulated users and validate the method, not
  real-world effect sizes.
- ESCI judges ~20 products per query. Full-corpus recall is measured against judged products only, so it is
  conservative.
- The demo runs one worker with in-memory demo state. SQLite in the container is not durable across restarts.
