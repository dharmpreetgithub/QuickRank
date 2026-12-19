Corpus: 1,215,854 US products; 8,955 test queries; 8.9 judged Exact products per query.

| System | Recall@10 | Recall@100 (95% CI) | Recall@1000 | p50 ms | p99 ms |
|---|---|---|---|---|---|
| `bm25` | 0.2292 | 0.4554 (0.4480-0.4626) | 0.6615 | 2.87 | 5.67 |
| `dense_exact` | 0.0829 | 0.2420 (0.2360-0.2480) | 0.5182 | 40.32 | 44.76 |
| `dense_ivf_nprobe8` | 0.0701 | 0.2031 (0.1975-0.2087) | 0.4199 | 0.31 | 0.43 |
| `dense_ivf_nprobe32` | 0.0777 | 0.2261 (0.2202-0.2320) | 0.4731 | 0.63 | 0.85 |
| `dense_ivf_nprobe128` | 0.0814 | 0.2362 (0.2301-0.2422) | 0.5008 | 1.70 | 2.18 |
| `hybrid_rrf_bm25_dense` | 0.1786 | 0.4552 (0.4479-0.4622) | 0.6995 | 3.91 | 6.71 |

| ANN index | top-100 overlap with exact search |
|---|---|
| `dense_ivf_nprobe8` | 0.7220 |
| `dense_ivf_nprobe32` | 0.8738 |
| `dense_ivf_nprobe128` | 0.9605 |
