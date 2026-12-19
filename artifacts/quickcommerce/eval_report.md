| System | NDCG@10 (95% CI) | MRR@10 | Out-of-stock in top 10 | Candidate recall |
|---|---|---|---|---|
| `v0_production` | 0.5097 (0.5027-0.5176) | 0.7122 | 31.1% | 0.709 |
| `bm25_qu` | 0.5319 (0.5266-0.5385) | 0.7652 | 35.2% | 0.948 |
| `dense_lsa` | 0.4731 (0.4669-0.4802) | 0.6997 | 38.2% | 0.939 |
| `dense_two_tower` | 0.5293 (0.5232-0.5354) | 0.7503 | 35.1% | 0.953 |
| `hybrid_rrf` | 0.5366 (0.5312-0.5428) | 0.7812 | 35.3% | 0.968 |
| `v1_hybrid_instock` | 0.7934 (0.7881-0.7990) | 0.9645 | 0.0% | 0.968 |
| `ltr_clicks_naive` | 0.8130 (0.8080-0.8184) | 0.9810 | 0.0% | 0.968 |
| `ltr_ipw_no_personalization` | 0.8205 (0.8158-0.8259) | 0.9880 | 0.0% | 0.968 |
| `quickrank` | 0.8228 (0.8180-0.8280) | 0.9882 | 0.0% | 0.968 |
| `ltr_oracle_labels` | 0.8688 (0.8641-0.8738) | 0.9895 | 0.0% | 0.968 |

| Comparison (NDCG@10) | Delta | 95% CI | p |
|---|---|---|---|
| quickrank vs v0_production | +0.3131 | +0.3066 to +0.3198 | 0.0005 |
| quickrank vs v1_hybrid_instock | +0.0294 | +0.0273 to +0.0316 | 0.0005 |
| quickrank vs ltr_clicks_naive | +0.0098 | +0.0088 to +0.0107 | 0.0005 |
| quickrank vs ltr_ipw_no_personalization | +0.0023 | +0.0017 to +0.0028 | 0.0005 |
| dense_two_tower vs dense_lsa | +0.0562 | +0.0502 to +0.0623 | 0.0005 |
| hybrid_rrf vs bm25_qu | +0.0047 | +0.0017 to +0.0076 | 0.0030 |
| ltr_oracle_labels vs quickrank | +0.0461 | +0.0425 to +0.0496 | 0.0005 |

| Query form | n | v0_production | v1_hybrid_instock | quickrank |
|---|---|---|---|---|
| alias_seen | 539 | 0.576 | 0.783 | 0.787 |
| alias_unseen | 399 | 0.106 | 0.693 | 0.699 |
| brand_only | 211 | 0.710 | 0.981 | 1.000 |
| brand_type | 662 | 0.717 | 0.906 | 0.964 |
| category | 279 | 0.287 | 0.506 | 0.575 |
| size_type | 335 | 0.445 | 0.620 | 0.826 |
| type | 1516 | 0.583 | 0.800 | 0.804 |
| typo | 487 | 0.180 | 0.783 | 0.787 |
| variant_type | 572 | 0.649 | 0.907 | 0.914 |
