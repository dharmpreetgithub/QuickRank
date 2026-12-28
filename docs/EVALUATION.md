# Evaluation

Every number on this page comes from a JSON report in `artifacts/`, written by the code that produced it.
Results fall into three kinds, which are never mixed:

| Kind | Source | Where |
|---|---|---|
| **Real data** | Amazon ESCI (US), human relevance labels | `artifacts/esci/`, `artifacts/catalog/` |
| **Simulated** | seeded dark-store world with a position-based click model | `artifacts/quickcommerce/` |
| **System performance** | HTTP benchmark on the 2-vCPU development machine; retrieval latencies in the reports were measured on the GitHub-hosted runner that built the release | `artifacts/benchmark.json`, `artifacts/esci/` |

There are no production results: QuickRank has not served real users.

Query-time changes measured after the release (same sessions, same labels, no retraining) are in
[M3_INTELLIGENCE.md](M3_INTELLIGENCE.md): romanisation variants raise the shipped system's NDCG@10 from 0.8228 to
0.8273 (+0.0045, 95% CI +0.0029 to +0.0063). The tables below are the release's own reports and still show 0.8228.

**Which build these numbers describe.** The reports in `artifacts/` are the ones shipped inside the
`artifacts-v2` release (built by the `artifacts` workflow, run 50617717679, from commit 269312e), so they
describe exactly the models a deployment serves. Training is multi-threaded and not bit-for-bit
reproducible. Compared with the earlier local build these reports replaced, the simulator results are
identical, retrieval recall agrees to the fourth decimal, and ranking NDCG moves by at most 0.001 (for
example LightGBM 0.8449 → 0.8448), well inside the confidence intervals.

## 1. Re-ranking real search results (ESCI Task 1)

US small version, official split. Test: 8,956 queries and 181,701 judged (query, product) pairs. Train:
18,692 queries; validation: 2,196 queries, carved out of official train by query-id hash. Metric: the
official KDD Cup 2022 NDCG over each query's judged list, with gains E = 1, S = 0.1, C = 0.01, I = 0. CIs
are 95% bootstrap intervals over queries.

![ESCI ranking](figures/esci_ranking.png)

| System | NDCG (95% CI) | NDCG@10 | MRR@10 | P@5 | Recall@10 |
|---|---|---|---|---|---|
| random order | 0.7462 (0.7425-0.7496) | 0.5779 | 0.6065 | 0.4358 | 0.5653 |
| two-tower cosine only | 0.8088 (0.8057-0.8118) | 0.6816 | 0.7228 | 0.5319 | 0.6533 |
| BM25, title | 0.8210 (0.8180-0.8238) | 0.6958 | 0.7559 | 0.5466 | 0.6628 |
| BM25, all fields | 0.8243 (0.8211-0.8272) | 0.7010 | 0.7574 | 0.5548 | 0.6664 |
| RRF: BM25 + two-tower | 0.8232 (0.8203-0.8262) | 0.7024 | 0.7575 | 0.5527 | 0.6708 |
| LightGBM, *leaky* in-sample dense features | 0.8227 (0.8196-0.8256) | 0.7016 | 0.7558 | 0.5521 | 0.6658 |
| LightGBM, no dense features | 0.8383 (0.8352-0.8412) | 0.7240 | 0.7865 | 0.5749 | 0.6857 |
| from-scratch LambdaMART, same features | 0.8442 (0.8414-0.8470) | 0.7346 | 0.7959 | 0.5867 | 0.6932 |
| **LightGBM LambdaMART, cross-fitted features** | **0.8448 (0.8419-0.8474)** | **0.7359** | **0.7971** | **0.5863** | **0.6951** |

Paired bootstrap against the best model (official NDCG):

| Comparison | Delta | 95% CI | p | Reading |
|---|---|---|---|---|
| vs BM25 title | +0.0238 | +0.0216 to +0.0258 | <0.001 | learned ranking beats the strongest single signal |
| vs leaky dense features | +0.0221 | +0.0199 to +0.0241 | <0.001 | cross-fitting fixes stacking leakage (DESIGN §4) |
| vs no dense features | +0.0065 | +0.0050 to +0.0081 | <0.001 | the two-tower adds signal once it stops leaking |
| vs no list-context features | +0.0023 | +0.0011 to +0.0035 | 0.001 | small; kept, cheap to compute |
| vs from-scratch LambdaMART | +0.0006 | -0.0005 to +0.0015 | 0.268 | **not significant**: the hand-written implementation matches LightGBM |

Context. The ESCI paper reports 0.83 for its baseline (a fine-tuned MS MARCO cross-encoder). The KDD Cup
2022 winner reports 0.9043, with a multilingual ensemble of large pretrained transformers scored on the
competition leaderboard. Metric implementations can differ slightly between codebases, so treat these as
reference points, not a head-to-head comparison. Nothing here uses pretrained language models.

**Deployable ranker.** The served model uses only features the deployed index can compute (title, brand,
colour, embeddings; no bullets or descriptions): 10 features and 171 trees. Its test NDCG is **0.8379
(0.8349-0.8406)**, NDCG@10 0.7237 and MRR@10 0.7848 (`artifacts/catalog/serving_report.json`).

## 2. Finding candidates in 1.2M products (full-corpus retrieval)

All 1,215,854 US products; 8,955 test queries; 8.9 judged Exact products per query on average. Recall@K is
the share of a query's judged Exact products found in the top K. Unjudged relevant products also exist,
so these numbers are conservative. Latency is per query, single-threaded search, measured on the GitHub-hosted
runner that built the release (slower and noisier than a dedicated machine; compare rows, not absolutes).

![ESCI retrieval](figures/esci_retrieval.png)

| Retriever | Recall@10 | Recall@100 (95% CI) | Recall@1000 | p50 | p99 |
|---|---|---|---|---|---|
| BM25 (title + brand + colour) | 0.2292 | 0.4554 (0.4480-0.4626) | 0.6615 | 4.03 ms | 13.84 ms |
| dense, re-ranking encoder, exact | 0.0829 | 0.2420 (0.2360-0.2480) | 0.5182 | 66.0 ms | 71.7 ms |
| dense, **retrieval encoder**, exact | 0.1294 | 0.3626 (0.3550-0.3694) | 0.6667 | 66.4 ms | 72.2 ms |
| dense, retrieval encoder, IVF nprobe 32 | 0.1213 | 0.3378 (0.3310-0.3446) | 0.6103 | 0.42 ms | 0.62 ms |
| dense, retrieval encoder, HNSW ef 256 | 0.1281 | 0.3593 (0.3521-0.3658) | 0.6565 | 0.66 ms | 1.13 ms |
| **hybrid RRF: BM25 + IVF nprobe 32** (served) | 0.2004 | **0.4945 (0.4873-0.5014)** | **0.7476** | 5.05 ms | 15.55 ms |

- **The second encoder is justified.** With the re-ranking encoder, hybrid Recall@100 is 0.4552, no better
  than BM25. With the dedicated retrieval encoder, hybrid beats BM25 by **+0.0391** (95% CI +0.0352 to
  +0.0426, p < 0.001), and Recall@1000 rises from 0.6615 to 0.7476.
- **BM25 is still the strongest single retriever** at K = 100. Dense retrieval helps most at depth. At
  K = 10 the fused list is below BM25 alone (0.2004 vs 0.2292), but the ranker re-orders the top 100, so
  depth recall is the right target for this stage.
- **ANN accuracy.** Top-100 overlap with exact search is 77.2% at IVF nprobe 8, 89.8% at nprobe 32 and 96.7%
  at nprobe 128. HNSW gives 82.2% at ef 64 and 95.1% at ef 256.
- **IVF vs HNSW, honestly.** HNSW at ef 256 retrieves more than the served IVF at nprobe 32 (dense Recall@100
  0.3593 vs 0.3378) for slightly more latency (0.66 vs 0.42 ms p50). IVF is served because it built 5.0x
  faster (20 s vs 98 s for 1.2M vectors), so rebuilding the index on every catalog refresh stays cheap, and
  its accuracy can be tuned per request through `nprobe`. Switching the served index to HNSW is a measured,
  open improvement, not a settled trade-off.

## 3. End to end over the full catalog

2,000 test queries. Each is retrieved from 1.2M products (BM25 ∪ IVF → RRF → top 100) and re-ranked by the
deployable LightGBM. Unjudged products count as irrelevant, so absolute values are low and conservative.
The comparison is what matters.

| | NDCG@10 (95% CI) | judged Exact in top 10 |
|---|---|---|
| retrieval order (RRF) | 0.1961 (0.1854-0.2065) | 0.2018 |
| + LightGBM re-ranking | **0.2357** (0.2237-0.2479) | 0.2383 |
| difference | **+0.0396** (+0.0311 to +0.0486), p < 0.001 | |

The evaluated bundle is the deployed one, with float16 encoder weights. (An earlier build compared float16
with float32 weights and found identical NDCG@10.) End-to-end latency on the build runner: p50 9.9 ms,
p99 30.5 ms.

## 4. Stock, position bias, personalisation (simulated)

These numbers come from release `artifacts-v2`, whose simulated catalogue has a pack-pricing units bug in 80
of 3,355 SKUs (fixed in code since; see CATALOG_VALIDATION.md). Re-measured on the corrected world with the
same sessions: the shipped ranker scores 0.8232 (+0.0005), and removing the price features scores 0.8237,
because simulated shoppers ignore price ([MODEL_COMPARISON_V3.md](MODEL_COMPARISON_V3.md)). That candidate
is not published yet.

ESCI has no stock, users or clicks, so these effects are tested in the simulator. Held-out days 24-29 give
5,000 searches. NDCG@10 is measured against ground truth that no model sees.

![Simulator](figures/sim_ranking.png)

| System | NDCG@10 (95% CI) | out of stock in top 10 |
|---|---|---|
| v0: BM25 + sales, stock-blind | 0.5097 (0.5027-0.5176) | 31.1% |
| v1: query understanding + hybrid RRF + stock filter | 0.7934 (0.7881-0.7990) | 0% |
| LambdaMART on raw clicks | 0.8130 (0.8080-0.8184) | 0% |
| IPW LambdaMART, no personalisation | 0.8205 (0.8158-0.8259) | 0% |
| **IPW LambdaMART + personalisation (QuickRank)** | **0.8228 (0.8180-0.8280)** | 0% |
| LambdaMART on true labels (ceiling) | 0.8688 (0.8641-0.8738) | 0% |

| Effect | Delta NDCG@10 | p |
|---|---|---|
| learned ranking over v1 | +0.0294 | <0.001 |
| position-bias correction (IPW vs naive clicks) | +0.0098 | <0.001 |
| personalisation features | +0.0023 | <0.001 |

The position-bias exponent estimated from the randomised slice is 0.998 (simulator truth 1.0).
Personalisation is statistically significant but practically small, so it is not presented as a driver of
the result. The simulator pipeline is deterministic: the v2 code reproduces the v1 numbers to four decimals.

## 5. System performance

Measured on 2 vCPU, Python 3.13, one uvicorn worker, Redis L2 cache. The load generator ran on the same
machine, 15 s per level, with no request errors.

| Endpoint | Concurrency | p50 | p99 | Throughput |
|---|---|---|---|---|
| `/v1/search` (dark store) | 1 | 1.30 ms | 5.28 ms | 574 req/s |
| | 8 | 15.5 ms | 29.7 ms | 510 req/s |
| | 32 | 65.4 ms | 92.5 ms | 494 req/s |
| `/v1/catalog/search` (1.2M products) | 1 | 8.44 ms | 13.3 ms | 113 req/s |
| | 8 | 69.6 ms | 106 ms | 114 req/s |
| | 32 | 345 ms | 543 ms | 95 req/s |

- At 32 concurrent clients, 21 of about 23,700 dark-store searches (0.09%) exceeded the 2× latency budget
  and were served by the stock-filtered first-stage fallback, not as errors.
- Throughput is CPU-bound on one worker. Catalog search saturates at ~113 req/s, so higher load needs more
  workers or replicas (DESIGN §8).
- In-process dark-store search (no HTTP): p50 0.87 ms, p99 1.28 ms. Stages: query understanding 0.02 ms,
  retrieval 0.62 ms, features 0.11 ms, model 0.09 ms.
- Catalog engine stages (p50, profiling run over 300 test queries): BM25 3.4 ms, dense 2.0 ms, fusion 0.2 ms, features + LightGBM 3.5 ms.

**Profiling fixes that these numbers reflect**

| Problem | Before | After |
|---|---|---|
| Arrow-backed pandas `iloc` building catalog results | 33.5 ms p50 (dev measurement, commit 8b30f35) | 7.7 ms p50, 12.4 ms p99 (`serving_report.json`) |
| pandas row access building dark-store responses (v1) | 272 req/s | 676 req/s single client (v1 measurement) |
| LambdaMART lambdas padded to the longest list (188) | 4.23 s per round | 0.25 s, identical output |

**Memory.** The full-corpus retrieval experiment peaked at 6.3 GB RSS with exact, IVF and HNSW indexes all
loaded. The service with both engines measured 3.5 GB RSS.

## Reproduce

```bash
make esci-data ESCI_RAW=<dir with the two ESCI parquet files>   # verifies the published SHA-256
make esci-ranking esci-retrieval catalog quickcommerce figures
```
Seeds are fixed throughout. The ESCI runs take ~1.5 h and the simulator ~20 min on 2 vCPU.
