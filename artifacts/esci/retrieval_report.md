Corpus: 1,215,854 US products; 8,955 test queries; 8.9 judged Exact products per query.

| System | Recall@10 | Recall@100 (95% CI) | Recall@1000 | p50 ms | p99 ms |
|---|---|---|---|---|---|
| `bm25` | 0.2292 | 0.4554 (0.4480-0.4626) | 0.6615 | 4.03 | 13.84 |
| `dense_exact` | 0.1294 | 0.3626 (0.3550-0.3694) | 0.6667 | 66.39 | 72.23 |
| `dense_ivf_nprobe8` | 0.1093 | 0.3048 (0.2981-0.3116) | 0.5452 | 0.24 | 0.31 |
| `dense_ivf_nprobe32` | 0.1213 | 0.3378 (0.3310-0.3446) | 0.6103 | 0.42 | 0.62 |
| `dense_ivf_nprobe128` | 0.1270 | 0.3536 (0.3462-0.3605) | 0.6438 | 0.97 | 1.23 |
| `dense_hnsw_ef64` | 0.1233 | 0.3496 (0.3426-0.3565) | 0.5437 | 0.25 | 0.50 |
| `dense_hnsw_ef256` | 0.1281 | 0.3593 (0.3521-0.3658) | 0.6565 | 0.66 | 1.13 |
| `hybrid_rrf_bm25_dense` | 0.2004 | 0.4945 (0.4873-0.5014) | 0.7476 | 5.05 | 15.55 |

| ANN index | top-100 overlap with exact search |
|---|---|
| `dense_ivf_nprobe8` | 0.7720 |
| `dense_ivf_nprobe32` | 0.8980 |
| `dense_ivf_nprobe128` | 0.9671 |
| `dense_hnsw_ef64` | 0.8219 |
| `dense_hnsw_ef256` | 0.9507 |
