# Deployment

## Target

| Option | Free tier fit | Verdict |
|---|---|---|
| Hugging Face Spaces, Docker SDK | 2 vCPU, 16 GB RAM | **not available** (the original target, abandoned): since mid-2026 a free account gets HTTP 402 "hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription" (verified by our CI deploy job on 20 Dec 2026 for account `chaos-claude-2preet1`). Static Spaces are still free but cannot run Python. |
| Render / Railway / Koyeb free | 512 MB RAM, sleep when idle | too little memory: the service peaks at ~3.5 GB RSS with the 1.2M-product catalog |
| Azure Container Apps on **Azure for Students** | consumption plan up to 4 vCPU / 8 GiB; $100 credit, no payment card, subscription is disabled (not billed) when the credit runs out | was the plan; **not in use**: the sign-up did not accept the university email (see below) |
| Oracle Cloud Always Free, Fly.io, Cloud Run | need a payment card at sign-up | not used (no spending risk without approval) |

## Current situation (26 Dec 2026)

- **Only the Streamlit demo is live.** Streamlit Community Cloud (no payment card) serves
  https://quickrank-wfs3g7tokmfmh7wiwxq2kp.streamlit.app from the `main` branch, file `demo/streamlit_app.py`: a Streamlit page over the
  same models and full catalog. Verification, memory and the reboot test: [DEMO.md](DEMO.md).
- **The FastAPI API is not publicly deployed.** `quickrank/serving/app.py` is implemented, built into the
  Docker image and smoke-tested by CI on every push (search, stock-aware ranking, catalog, UI, metrics,
  restart), but no free host without a payment card has the ~3.7 GB of memory it needs.
- **Azure:** not in use. The Azure for Students sign-up did not accept the university email, so no
  subscription exists. The `deploy` job in `ci.yml` stays dormant: it skips with a warning while the
  `AZURE_*` secrets are absent.
- **If a host with ~4 GB becomes available** (for example Oracle Cloud Always Free, which needs a payment
  card for verification), the CI-tested Docker image runs there unchanged, FastAPI included.

## How a deployment is built

```
artifacts.yml (manual) ─► download ESCI, train everything, evaluate ─► GitHub Release artifacts-v2
git push main ─► ci.yml
   test    ruff + pytest (567 tests) + catalogue validation
   demo    clean install of demo/requirements.txt → visitor flow on the real release → storefront, commerce and
           discovery browser tests in headless Chrome at 1280 and 375 px
   docker  build (bakes in the release) → smoke test → restart → smoke test → push to ghcr.io (main only)
   deploy  Azure login (OIDC) → offer/spending-limit guard → create or update the Container App
           → the same smoke test against the public URL
```

The image never trains models. Artifacts are versioned release assets, so a deployment is reproducible
from a commit plus a release tag, and builds stay fast.

## Azure plan and cost bounds

Not deployed yet. The planned shape, chosen so that it fits the $100 student credit:

- Azure Container Apps, consumption plan, one app with **2.5 vCPU / 5 GiB**, **min replicas 0, max replicas 1**.
  Scale-to-zero means nothing is billed while nobody is using it; max 1 replica caps the burn rate.
- Image from GitHub Container Registry (public, free), so no Azure Container Registry.
- No Log Analytics workspace (`logs-destination none`), so no log ingestion charges.
- GitHub Actions signs in with OpenID Connect (a federated credential), so no client secret is stored anywhere.
- The deploy job refuses to create anything unless the subscription reports the Azure for Students offer
  with its spending limit on.

Estimate, using the published consumption price of $0.000024 per vCPU-second and $0.000003 per GiB-second
and the monthly free grant of 180,000 vCPU-seconds and 360,000 GiB-seconds:

| Usage per month | Active hours | Estimated cost |
|---|---|---|
| Demo traffic (tens of visits) | up to 20 | $0 (inside the free grant) |
| Heavy demo use | 100 | about $22 |
| Worst case: kept busy 24/7 | 744 | about $195; the credit would run out in about two weeks and Azure disables the subscription instead of billing |

## One-time setup (account owner)

1. Sign up for **Azure for Students** (azure.microsoft.com/free/students) with a personal Microsoft account,
   verifying student status with the university email. No card is requested.
2. Create the resource group `quickrank-rg` (Central India) and register the `Microsoft.App` resource provider
   on the subscription (Subscriptions → Resource providers).
3. App registrations → New registration `quickrank-github-deploy`. Under Certificates & secrets →
   Federated credentials, add a *GitHub Actions deploying Azure resources* credential for
   `dharmpreetgithub/QuickRank`, branch `main`. No client secret is created.
4. On `quickrank-rg` → Access control (IAM), give that app the **Contributor** role (resource group scope only).
5. Optional: a $10 monthly budget with e-mail alerts (Cost Management → Budgets).
6. Repository secrets: `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`.
7. After the first push to `main`, make the container package public (GitHub → Packages → quickrank →
   Package settings → Change visibility → Public); Azure pulls it anonymously. The deploy job checks this
   and says so if it is still private.

The model release is published by running **Actions → artifacts → Run workflow** (tag `artifacts-v2`); it
takes about 1 h 40 min on a GitHub runner. `artifacts-v2` was published this way on 20 Dec 2026 (run 50617717679,
1,318,098,891 bytes, sha256 `42f05385d26eaacaa39de857811182355c49d482fa92e351abeac7bbe71cb803`); the public
download was verified against that checksum.

Nothing in this setup can cost money. The JWT secret is generated per process when `QR_JWT_SECRET` is unset.
That is acceptable for the public demo, whose tokens are short-lived and scoped. For any non-demo use, set
it as a secret.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `QR_ARTIFACTS` | `/data/quickcommerce` | simulator world, SQLite DB, rankers |
| `QR_CATALOG_ARTIFACTS` | `/data/catalog` | ESCI catalog index; the catalog tab is disabled if missing |
| `QR_JWT_SECRET` | random per process | HS256 signing key (32+ characters) |
| `QR_REDIS_URL` | unset | L2 candidate cache; unset = in-process L1 only |
| `QR_LATENCY_BUDGET_MS` | 80 | ranking is skipped beyond 60% of the budget |
| `QR_RATE_PER_S` / `QR_RATE_BURST` | 20 / 40 | token bucket per JWT subject |
| `QR_DEMO` | 1 | enables `/v1/demo/*` |
| `QR_BOOTSTRAP` | quick | build a small world on first start if no artifacts are present |
| `PORT` | 7860 | listen port |

## Local

```bash
make artifacts                       # ~1 h on 2 vCPU: simulator + ESCI + catalog index
export QR_JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
make serve                           # http://localhost:8000
docker compose up --build            # API + Redis, artifacts mounted from ./artifacts
```

## Operating notes

- **Memory.** Peak RSS with both engines is 3.68 GB (measured locally after 60 catalog queries); the
  container gets 5 GiB. The simulator engine uses ~300 MB. The catalog engine is dominated by the FAISS IVF index
  (1.2M × 128 float32 ≈ 620 MB), the BM25 matrices, and the encoder's hashed embedding table.
  `retrieval_report.json` records peak RSS.
- **Cold start.** Loading both engines took 8 s locally. On Azure, a request that arrives while the app is
  scaled to zero waits for the image pull plus that load, so the first visit after an idle period is slow;
  later requests are not. The re-rank vectors are read fully into RAM at load, because memory-mapping them
  made the first ~30 queries after a start pay disk reads (median re-rank 375 ms vs 3.4 ms). `/readyz` stays
  503 until loading finishes.
- **Single worker.** Each uvicorn worker holds its own indexes and its own in-memory stock. Multi-worker
  needs inventory fan-out through a log (see DESIGN.md, scaling out).
- **State.** Demo stock edits are in memory and reset on restart. The SQLite file lives in the container's
  writable layer, so it is not durable across container restarts. That is acceptable for a demo; production
  would use Postgres.
