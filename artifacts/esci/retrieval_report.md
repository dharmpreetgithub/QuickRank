Corpus: 1,215,854 US products; 8,955 test queries; 8.9 judged Exact products per query.

| System | Recall@10 | Recall@100 (95% CI) | Recall@1000 | p50 ms | p99 ms |
|---|---|---|---|---|---|
| `bm25` | 0.2292 | 0.4554 (0.4480-0.4626) | 0.6615 | 2.91 | 5.91 |
| `dense_exact` | 0.1294 | 0.3626 (0.3550-0.3694) | 0.6667 | 38.96 | 43.58 |
| `dense_ivf_nprobe8` | 0.1096 | 0.3048 (0.2980-0.3114) | 0.5455 | 0.29 | 0.41 |
| `dense_ivf_nprobe32` | 0.1214 | 0.3379 (0.3312-0.3445) | 0.6105 | 0.60 | 0.81 |
| `dense_ivf_nprobe128` | 0.1268 | 0.3536 (0.3463-0.3604) | 0.6438 | 1.57 | 2.00 |
| `dense_hnsw_ef64` | 0.1233 | 0.3496 (0.3425-0.3565) | 0.5437 | 0.25 | 0.51 |
| `dense_hnsw_ef256` | 0.1280 | 0.3593 (0.3520-0.3658) | 0.6564 | 0.67 | 1.10 |
| `hybrid_rrf_bm25_dense` | 0.2005 | 0.4945 (0.4873-0.5013) | 0.7476 | 3.90 | 6.88 |

| ANN index | top-100 overlap with exact search |
|---|---|
| `dense_ivf_nprobe8` | 0.7719 |
| `dense_ivf_nprobe32` | 0.8980 |
| `dense_ivf_nprobe128` | 0.9671 |
| `dense_hnsw_ef64` | 0.8219 |
| `dense_hnsw_ef256` | 0.9507 |
