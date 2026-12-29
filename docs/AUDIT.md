# Final audit (security, reliability, performance, quality)

Each finding is listed with its fix and how the fix is verified. This audit was written when Hugging Face Spaces
was the deployment target; that host was abandoned (HTTP 402, see DEPLOYMENT.md). The public demo now runs on
Streamlit Community Cloud and the FastAPI service is not publicly deployed.

## Security

| # | Finding | Fix | Verified by |
|---|---|---|---|
| S1 | Behind the Hugging Face reverse proxy, every client shares one IP, so the per-IP demo-token limit becomes a single global bucket | uvicorn `--proxy-headers`, trusted proxies configurable (`QR_TRUSTED_PROXIES`) | entrypoint review |
| S2 | No browser security headers | CSP (no inline script), `nosniff`, no-referrer, permissions-policy, `frame-ancestors` limited to Hugging Face | `test_security_headers_and_error_shape` |
| S3 | Inline `<script>` would force `script-src 'unsafe-inline'` | UI script moved to `/static/app.js` | same test |
| S4 | Validation errors leaked FastAPI's internal error format | uniform `{"error": {...}}` body for 422 | same test |
| S5 | Anonymous demo users could change real stock | `inventory:demo` scope: store 0 only, in memory only, resettable | `test_demo_token_is_sandboxed` (checks the DB stays untouched) |
| S6 | JWT `alg: none` / wrong key / expiry | algorithm pinned, required claims, issuer check | `test_jwt_issue_verify_and_reject` |
| S7 | Credential storage | scrypt hash, constant-time compare, equal work for unknown clients | `test_client_secret_hashing` |
| S8 | XSS through product titles (external ESCI text) | every dynamic string escaped in the UI | code review (`esc()` in app.js) |
| S9 | Missing `QR_JWT_SECRET` | per-process random key plus a startup warning; documented as demo-only | entrypoint test |
| S10 | Container user | non-root uid 1000 (the Hugging Face requirement) | Dockerfile |

No secrets are in the repository, and `.gitignore` excludes data and model binaries.

## Reliability

| # | Finding | Fix | Verified by |
|---|---|---|---|
| R1 | Tests shared a mutable artifacts directory, so persisted stock changes leaked between runs | session fixture copies artifacts to a fresh temp dir | the test suite run repeatedly |
| R2 | Real-data jobs were OOM-killed (6.2 GB feature build; 970k-pair encoder) | text once per product, sparse features, per-batch featurisation, separate end-to-end process | full runs completed; peaks recorded |
| R3 | The `make artifacts` target did not match the evaluated pipeline (no retrieval encoder) | Makefile mirrors the exact commands; catalog build split in two | rebuild gave a byte-identical serving ranker |
| R4 | UI reports looked in the wrong folder on deployments | sibling `esci/` discovery | `test_meta_finds_reports_in_sibling_esci_folder` |
| R5 | Docker `chown -R` after a 1.4 GB download would double the image | user created before the download | Dockerfile review |
| R6 | CPU PyTorch index unverifiable from the build machine | falls back to the PyPI wheel | CI on first push |
| R7 | Overload | latency-budget skip, hard timeout to first-stage order, bounded queues with 503 | 0.09% fallbacks, 0 errors at 32 concurrent clients |

## Performance

| # | Finding | Fix | Result |
|---|---|---|---|
| P1 | Arrow-backed pandas `iloc` in catalog results | object arrays | 33.5 → 7.7 ms p50 |
| P2 | LambdaMART lambdas padded to the 188-item list maximum | length buckets | 17x faster per round, identical |
| P3 | Deploy bundle over GitHub's 2 GiB asset limit | float16 encoders, BM25 CSC rebuilt at load | 2.1 → 1.4 GB, NDCG unchanged |
| P4 | `BaseHTTPMiddleware` creates a task per request | pure ASGI middleware | design |

## Scientific validity

| # | Finding | Fix | Result |
|---|---|---|---|
| V1 | Stacking leakage from the encoder trained on the ranker's own queries | 3-fold cross-fitting | 0.8227 → 0.8448 NDCG (released build) |
| V2 | The same leak would have reached the deployed ranker | serving ranker trained on persisted out-of-fold scores | `build_serving.py` asserts full coverage |
| V3 | Retrieval-encoder data could include test queries | every test and val query removed by id and by text (1 text overlap found) | `retrieval_encoder_report.json` |
| V4 | Encoder overfitting after epoch 1 | best-epoch restore on validation | reports list per-epoch validation |
| V5 | Overstated claims in my first draft of the docs (HNSW memory figure) | replaced with measured build time and recall | EVALUATION §2 |

## Not verified in this environment (needs the account owner)

- Docker build and container run: no Docker daemon here. CI builds and smoke-tests the image on first push. The entrypoint was tested directly from an empty data directory.
- GitHub Actions runs: they needed repository access (since verified: CI runs on every push). The Hugging Face deployment was abandoned (see DEPLOYMENT.md).
