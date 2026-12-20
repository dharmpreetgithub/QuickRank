Corpus: 1,215,854 US products; 8,955 test queries; 8.9 judged Exact products per query.

| System | Recall@10 | Recall@100 (95% CI) | Recall@1000 | p50 ms | p99 ms |
|---|---|---|---|---|---|
| `bm25` | 0.2292 | 0.4554 (0.4480-0.4626) | 0.6615 | 4.17 | 13.91 |
| `dense_exact` | 0.0829 | 0.2420 (0.2360-0.2480) | 0.5182 | 65.98 | 71.66 |
| `dense_ivf_nprobe8` | 0.0697 | 0.2026 (0.1970-0.2081) | 0.4193 | 0.25 | 0.42 |
| `dense_ivf_nprobe32` | 0.0775 | 0.2258 (0.2199-0.2318) | 0.4725 | 0.44 | 0.57 |
| `dense_ivf_nprobe128` | 0.0813 | 0.2361 (0.2301-0.2422) | 0.5006 | 1.01 | 1.34 |
| `hybrid_rrf_bm25_dense` | 0.1784 | 0.4552 (0.4479-0.4621) | 0.6996 | 5.20 | 15.15 |

| ANN index | top-100 overlap with exact search |
|---|---|
| `dense_ivf_nprobe8` | 0.7218 |
| `dense_ivf_nprobe32` | 0.8736 |
| `dense_ivf_nprobe128` | 0.9605 |
