# Deployment

## Target

| Option | Free tier fit | Verdict |
|---|---|---|
| Hugging Face Spaces, Docker SDK | 2 vCPU, 16 GB RAM | **not available**: since mid-2026 a free account gets HTTP 402 "hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription" (verified by our CI deploy job on 20 Dec 2026 for account `chaos-claude-2preet1`). Static Spaces are still free but cannot run Python. |
| Render / Railway / Koyeb free | 512 MB RAM, sleep when idle | too little memory: the service peaks at ~3.5 GB RSS with the 1.2M-product catalog |
| Azure Container Apps on **Azure for Students** | consumption plan up to 4 vCPU / 8 GiB; $100 credit, no payment card, subscription is disabled (not billed) when the credit runs out | **chosen**, pending the account owner's sign-up |
| Oracle Cloud Always Free, Fly.io, Cloud Run | need a payment card at sign-up | not used (no spending risk without approval) |

## How a deployment is built

```
git push main ─► ci.yml: lint → tests → docker build → container smoke test → deploy (when its secrets exist)
artifacts.yml (manual) ─► download ESCI, train everything, evaluate ─► GitHub Release artifacts-v2
container start ─► entrypoint downloads the release tarball (ARTIFACTS_URL) and loads both engines
                 └─ no release reachable? it builds a small simulated world instead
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

The steps are in the project report: Azure for Students sign-up, one resource group, one app registration
with a GitHub federated credential, and three repository secrets (`AZURE_CLIENT_ID`, `AZURE_TENANT_ID`,
`AZURE_SUBSCRIPTION_ID`). The model release is published by running **Actions → artifacts → Run workflow**
(tag `artifacts-v2`); it takes a few hours on a GitHub runner.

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

- **Memory.** The simulator engine uses ~300 MB. The catalog engine is dominated by the FAISS IVF index
  (1.2M × 128 float32 ≈ 620 MB), the BM25 matrices, and the encoder's hashed embedding table.
  `retrieval_report.json` records peak RSS.
- **Cold start.** Loading the catalog takes tens of seconds. `/readyz` stays 503 until it finishes, and the
  Docker healthcheck has a 300 s start period.
- **Single worker.** Each uvicorn worker holds its own indexes and its own in-memory stock. Multi-worker
  needs inventory fan-out through a log (see DESIGN.md, scaling out).
- **State.** Demo stock edits are in memory and reset on restart. The SQLite file lives in the container's
  writable layer, so it is not durable across container restarts. That is acceptable for a demo; production
  would use Postgres.
