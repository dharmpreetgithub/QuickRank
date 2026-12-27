# artifacts-v2 vs the v3 candidate (corrected pack pricing)

Status: **v3 candidate, not published.** `artifacts-v2` is unchanged and remains the live release. Numbers
from `scripts/compare_models.py` (raw output: [MODEL_COMPARISON_V3.json](MODEL_COMPARISON_V3.json)).

## What changed and what did not

| | artifacts-v2 | v3 candidate |
|---|---|---|
| Simulator pack pricing | grams compared with pieces (bug) | pieces converted with a declared piece weight ([CATALOG_VALIDATION.md](CATALOG_VALIDATION.md)) |
| Products / users / stores / sessions | 3,355 / 4,000 / 24 / 84,000 | identical |
| Prices changed | | 97 (80 bug fixes: apple 1 kg, mango 6 pc, soap 4 pc; 17 tissue packs "100 pc" → "12 pc") |
| Catalogue checks (products with errors) | 80 | **0** |
| Price range | Rs 1 – 27,267 | Rs 9 – 1,762 |
| Retrained | | query classifier, two-tower encoder, all LambdaMART variants (same config and seeds) |
| ESCI models, 1.2M catalogue index, ESCI reports | | byte-identical (real Amazon data has no prices) |
| Release package | 1,318,098,891 bytes | 1,318,518,710 bytes, sha256 `59f9e9e4…98d32620` (local build) |

The simulated shoppers' behaviour (relevance, clicks, purchases) does not depend on price, so both versions
are trained on the same logs and evaluated on **the same 5,000 held-out sessions** (days 24–29). That was
checked, not assumed: every retrieval baseline scores identically per session in both runs. The v2 numbers
below are reproduced exactly from the released models by regenerating v2's simulator truth with the v2 code.

## Ranking quality (NDCG@10, same sessions, paired bootstrap)

| system | v2 | v3 | Δ (95% CI) | p |
|---|---|---|---|---|
| v0_production (BM25 + sales, stock-blind) | 0.5097 | 0.5097 | 0 | 1.0 |
| hybrid_rrf (BM25 + two-tower, RRF) | 0.5366 | 0.5366 | 0 | 1.0 |
| v1_hybrid_instock | 0.7934 | 0.7934 | 0 | 1.0 |
| ltr_clicks_naive | 0.8130 | 0.8125 | −0.0005 (−0.0009, −0.0002) | 0.0005 |
| ltr_ipw_no_personalization | 0.8205 | 0.8207 | +0.0002 (−0.0002, +0.0005) | 0.40 |
| **quickrank** (IPW LambdaMART + stock filter, shipped) | **0.8228** | **0.8232** | **+0.0005 (0.0000, +0.0009)** | 0.05 |
| ltr_oracle_labels (ceiling) | 0.8688 | 0.8692 | +0.0004 (−0.0006, +0.0014) | 0.49 |

Retrieval is unchanged by construction: Recall@100 of the hybrid candidate set is 0.9682 in both (the
retrievers do not use price). MRR of the shipped ranker: 0.9882 → 0.9877.

**No regression, and no meaningful change.** +0.0005 NDCG@10 is 0.06% relative, its interval touches zero
(p = 0.05), and MRR moved the other way. Read it as "the same ranker", not as an improvement.

## Why the fix barely moves the metric: the price-feature ablation

| shipped ranker retrained on v3 data | NDCG@10 |
|---|---|
| with price features (`log_price`, `price_z_in_type`) | 0.8232 |
| without them (constant in training, so never split on) | 0.8237 |
| contribution of price features | −0.0005 (−0.0010, −0.0001), p = 0.03 |

Price features *slightly hurt* in this simulator, and their share of split gain is ~1.5% in both versions.
The reason is the simulator, not the model: simulated shoppers judge relevance, stock, diet and brand, never
price, so price can only add noise. Correcting 80 prices therefore cannot improve ranking here. What the fix
does change is everything a shopper sees: prices, unit prices, budget filters, sorting, baskets, and the
substitute price penalty.

What that means for the project:
- The pricing fix is a **data-correctness fix**, justified by the catalogue checks, not by NDCG.
- To claim price-aware ranking, the simulator needs price-sensitive shoppers (a per-user price elasticity
  in `session_gain`); until then the honest statement is "price features are inert in this simulator".
- Keeping the features is still the right default: in a real store price matters, and they cost nothing.

## The old models on the corrected catalogue (fix data, don't retrain)

The v2 rankers served on the v3 catalogue score 0.8228; retraining adds +0.0005 (0.0000, +0.0009), p = 0.04.
Because price carries no signal here, the stale models degrade gracefully. In a world where it did, serving
models trained on distorted features would be the larger risk; that is why the release ships models and
data together and the catalogue check runs in CI.

## Substitutes

For 3,000 test sessions whose best true match was out of stock at the shopper's store:

| | v2 | v3 |
|---|---|---|
| mean true gain of QuickRank's top-3 substitutes (0–4: relevance 0–3, +1 for the shopper's favourite brand) | 3.0141 | 3.0141 |
| median \|log unit-price ratio\| to the wanted item | 0.1092 | 0.1098 |
| substitutes within 25% of the wanted item's unit price | 79.3% | 79.3% |

Substitutes are the same type and closest in embedding space, pack size and price; the 80 corrected SKUs are
a small share of out-of-stock cases, so the aggregate is unchanged. For those SKUs the change is visible:
an "Apple 1 kg" no longer looks 100x pricier than "Apple 4 pc", so its price penalty is meaningful again.

## Latency (in-process `SearchEngine.search`, 500 logged queries, 2 vCPU)

| | p50 | p95 | p99 |
|---|---|---|---|
| v2 | 0.93 ms | 1.71 ms | 1.95 ms |
| v3 | 0.93 ms | 1.69 ms | 1.76 ms |

## Validation of the candidate artifacts

- `scripts/validate_catalog.py --release`: 0 errors, 0 warnings.
- Storefront browser test on the extracted candidate: 51 checks at 1280 px and 375 px, no JS errors.
- Shopping-assistant benchmarks on the candidate: all invariants hold, 100% on both sets.
- Reproducibility: the pipeline is deterministic (seed 7); the full quick-commerce rebuild takes ~20 min on
  2 vCPU (`make quickcommerce`); ESCI artifacts are carried over unchanged.

## Publishing (needs approval)

To publish, the candidate would be released as a new tag `artifacts-v3` (never replacing `artifacts-v2`), and
the demo's `RELEASE`/`SHA256` constants switched on a branch, tested on a separate Streamlit app, and only
then proposed for `main`. Rollback is switching the two constants back.
