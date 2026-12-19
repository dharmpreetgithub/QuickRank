# Design decisions

Each section gives the decision, the alternatives considered, and why. Numbers quoted elsewhere come from
`artifacts/*.json`, produced by the code in this repo.

## 1. Problem framing: what is the label?

A quick-commerce shopper can only buy what *this* dark store has *right now*. So the target for a search is
not "query-product relevance" alone but a **session gain**:

```
gain = relevance(query, product)                  # 0..3: exact type+attributes / attribute mismatch / same category / none
     + 1 if relevance >= 2 and brand is the user's favourite in that category
     = 0 if the product is out of stock at the user's store today
     = 0 if the user is vegetarian and the product is not
```

NDCG@10 is computed against the ideal ranking over the **whole catalog**, not just the retrieved list, so
a relevant item that retrieval never surfaced counts against the system.

## 2. Why a simulator, and how it is kept honest

There is no public quick-commerce dataset with stock, users and clicks. The simulator
(`quickrank/data/simulator.py`) holds hidden ground truth (intents, favourite brands, dietary constraint,
product quality) that **no model ever reads**. Models see only queries, impressions, clicks, purchases,
catalog and inventory, the same data a real search team has. Hidden truth is used only to (a) generate
clicks and (b) score the held-out test days.

Guarding against "solving your own simulator":
- Hinglish aliases are split into *seen* (in the production synonym lexicon) and *unseen* spellings that only
  simulated users type. Unseen ones have to be recovered by spell correction, character n-gram embeddings or
  the learned query classifier.
- The click model is the standard position-based model, but its parameters are never given to the ranker:
  the position-bias exponent is **estimated** from a 5% randomised traffic slice.
- The ranker is trained on **clicks**. An "oracle" ranker trained on true labels is reported separately as a
  ceiling, never as the result.
- Strong baselines are included: v1 (query understanding + hybrid RRF + stock filter) already captures most
  of the easy wins, and the learned ranker is compared against it, not just against BM25.

To check the components against real human labels, `quickrank/data/esci.py` runs the retrieval stack on
Amazon's Shopping Queries (ESCI) dataset; it needs the dataset to be downloaded locally.

## 3. Temporal protocol (no leakage)

| Days | Traffic served by | Used for |
|---|---|---|
| 0-9 | v0: BM25F + sales, synonyms only, stock-blind | query classifier, two-tower encoder, propensity |
| 10-21 | v1: QU + hybrid RRF + stock filter | ranker training (features point-in-time) |
| 22-23 | v1 | ranker validation / early stopping |
| 24-29 | none (held out) | evaluation |

Behavioural features (debiased CTR, user brand affinity...) are computed by replaying the logs day by day:
a session on day *d* sees statistics from days < *d* only.

Training the ranker on logs of the retrieval stack it will rank (v1) rather than on v0 was a deliberate fix:
an early version trained on v0 lists underperformed RRF because the served candidate set (200 hybrid
candidates, including dense-retrieval noise) looked nothing like the training lists.

## 4. Retrieval

- **BM25F** over fields (type, brand, variant, title, category) with per-field weights and length
  normalisation. The saturated, idf-weighted doc-term matrix is precomputed, so scoring is a sparse column
  gather.
- **Two-tower dense retrieval**: shared tower over char 2-4-gram TF-IDF, initialised with LSA (SVD) and
  fine-tuned with an in-batch-negatives softmax loss on (query, clicked product) pairs. Gradients are
  hand-derived (no autograd available here) and checked against finite differences in `tests/`.
  Char n-grams give typo and Hinglish robustness that word embeddings would not.
- **IVF ANN index**: k-means coarse quantiser plus exact scoring inside probed lists. At ~3.4k SKUs exact
  search is already fast. The index exists for catalog growth; the recall/latency trade-off is measured
  on a 200k-vector set.
- **Category channel**: broad intents ("sabzi", "snacks") pull the category's best sellers.
- **Fusion: Reciprocal Rank Fusion.** BM25 and cosine scores are on different, query-dependent scales;
  ranks are not. Raw scores and ranks are still passed to the ranker as features.

## 5. Ranking

- **LambdaMART from scratch**: lambdas for all queries computed at once on a padded [Q, L, L] tensor,
  Newton-boosted trees (fit target g/h with weight h, like XGBoost/LightGBM; sklearn's CART is used only as
  a split finder), leaf values set by the Newton step. Without the Newton split objective, inverse-propensity
  weights produced squared-error outliers and the IPW model barely trained. That bug was found and fixed
  during development.
- **Unbiased learning-to-rank**: each preference pair is weighted by the inverse examination propensity of
  the clicked item's logged position, clipped at 1/0.1 to bound variance.
- **Propensity estimation by intervention**: 5% of searches have their top-10 shuffled. Under the shuffle,
  expected relevance is equal at every position, so CTR(k)/CTR(1) estimates the examination probability.
- **Early stopping on IPS-weighted pairwise loss.** IPS-weighted click NDCG@10 on validation was too noisy
  and stopped training after 1-4 trees. The smoother pairwise loss gives a usable curve.
- **Serving-optimised inference**: trees are compiled into flat arrays and evaluated for all trees x all
  candidates simultaneously, one tree level per numpy op.
- **Rerank depth 60**: the ranker only saw top-of-list items in training, so it re-orders the head of the
  first-stage list instead of all 200 candidates.

## 6. Availability is a constraint, not a feature

An item that cannot arrive in 10 minutes should not compete with one that can. Stock is applied as a hard
rule after scoring (filter, or demote with "notify me"), not learned. Exact matches that are out of stock
are returned separately with **in-stock substitutes** (same product type, nearest in embedding space,
penalised for pack-size and price distance).

## 7. Serving architecture

```
client -> RequestContext middleware (request id, timing, metrics, JSON logs)
       -> JWT auth + scope check + token-bucket rate limit
       -> query understanding (~0.1 ms)
       -> candidate cache  L1 in-process LRU/TTL -> L2 Redis (circuit breaker) -> retrieval on miss
       -> availability mask from in-memory stock matrix
       -> features + LambdaMART on the head (thread pool, latency budget)
       -> stock rule + substitutes -> response
       -> search log enqueued (write-behind batch writer -> SQLite)
inventory events -> validate -> apply to memory (visible to the next search) -> idempotent write-behind
```

**Cache design under live inventory.** The cache stores retrieval candidates keyed by normalised query and
index version. Retrieval does not depend on user or store, so availability and personalisation are applied
after the cache on every request. A stock change therefore never invalidates anything, and a single entry
serves every store.

**Failure handling**
| Failure | Behaviour |
|---|---|
| Redis down / slow | circuit breaker opens after 5 failures; L1-only for 10 s, then half-open probe |
| Ranking over budget | engine skips the model and serves first-stage order (`degraded: ranking_skipped_budget`) |
| Ranking hangs | `asyncio.wait_for` at 2x budget returns stock-filtered first-stage results (`degraded: timeout`) |
| Model exception | caught; RRF order served (`degraded: ranking_error`) |
| DB write failure | batch retried with exponential backoff, then dropped and counted in metrics |
| Inventory producer floods | bounded queue, HTTP 503 + `Retry-After` |
| Duplicate inventory delivery | idempotency key checked in memory and enforced by a UNIQUE constraint |

**Security**: client secrets stored as scrypt hashes; constant-time comparison; equal work for unknown
clients; HS256 JWT with required `exp/iat/sub`, issuer check, algorithm pinned (the `none` algorithm is
rejected, which is tested); scopes per endpoint; all SQL parameterised; pydantic validation with length limits.

## 8. Scaling out (not built; what would change)

- Multiple API workers each hold the indexes (tens of MB). Inventory events would go through a log
  (Kafka/Redpanda) that every worker consumes, instead of HTTP to one process.
- Rate limiting moves to Redis (atomic Lua token bucket).
- SQLite -> PostgreSQL. The schema already uses only portable types and constraints.
- Per-city catalogs: shard indexes by city; the candidate cache key already includes the index version.
- Model rollout: `model_registry` stores artifact hashes; the next step is shadow scoring + interleaving.

## 9. Known limitations

- All quality numbers come from simulated users. They show the method works when the assumed click model
  holds; real traffic would need an online A/B test or interleaving.
- The two-tower encoder is a linear projection of char n-grams, not a transformer. It was chosen because no
  deep-learning framework is available here. A fine-tuned small BERT/MiniLM would be the next step.
- Feedback loops: the ranker is trained on v1 logs; retraining on its own logs needs continued
  randomisation to keep propensities identifiable.

## 10. Development log: measured fixes

| Problem found | Evidence | Fix |
|---|---|---|
| Click-trained ranker lost to RRF | ranker trained on v0 lists scored below the v1 baseline | train on logs of the retrieval stack it ranks (v1), rerank only the head |
| IPW model barely trained | early stop after 1 tree; IPS val metric flat | Newton split objective (g/h, weight h); clipped propensities |
| Early stopping too noisy | IPS click-NDCG@10 picked iteration 1-4 | IPS-weighted pairwise loss as stopping metric |
| Low API throughput | c=1: 272 req/s, p50 3.0 ms; pandas `iloc` per result item | pre-rendered product rows → 676 req/s, p50 1.18 ms |
