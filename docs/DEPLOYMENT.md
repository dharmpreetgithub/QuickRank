# Deployment

## Target: Hugging Face Spaces (Docker)

| Option | Free tier fit | Verdict |
|---|---|---|
| Hugging Face Spaces, Docker SDK | 2 vCPU, 16 GB RAM, public URL, builds from a Dockerfile | **chosen**: the real-catalog index needs ~3 GB RAM |
| Render free web service | 512 MB RAM, sleeps when idle | too little memory for the 1.2M-product index; fine for the simulator-only demo |
| Fly.io / Railway | need a payment card | not used (no spending without approval) |
| Kubernetes / ECS | not free | the design notes for scaling out are in DESIGN.md |

## How a deployment is built

```
git push main ─► ci.yml: lint → tests → docker build → container smoke test
                      └─(success)─► deploy-hf.yml: mirror the repo to the Space
artifacts.yml (manual) ─► download ESCI, train everything, evaluate ─► GitHub Release tarball
Space build ─► Dockerfile downloads the Release tarball (ARTIFACTS_URL)
             └─ no release yet? the entrypoint builds a small simulated world on first start
```

The image never trains models. Artifacts are versioned release assets, so a deployment is reproducible
from a commit plus a release tag, and builds stay fast.

## One-time setup (account owner)

1. Create a Hugging Face account and a **new Space**: SDK **Docker**, hardware **CPU basic (free)**, public.
2. Create a Hugging Face **access token** with write permission (Settings → Access Tokens).
3. In the GitHub repo, under Settings → Secrets and variables → Actions:
   - add the secret `HF_TOKEN` with that token,
   - add the variable `HF_SPACE` set to `<hf-username>/<space-name>`.
4. Run the **artifacts** workflow once (Actions → artifacts → Run workflow, tag `artifacts-v2`). It takes
   about an hour on a GitHub runner and publishes `quickrank-artifacts.tar.gz`.
5. Push to `main`, or run **deploy-hf** manually. The Space builds and starts at
   `https://<hf-username>-<space-name>.hf.space`.

Nothing in this setup costs money. The JWT secret is generated per process when `QR_JWT_SECRET` is unset.
That is acceptable for the public demo, whose tokens are short-lived and scoped. For any non-demo use, set
it as a Space secret.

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
| `PORT` | 7860 | listen port (the Spaces convention) |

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
  writable layer, so it is not durable across Space restarts. That is acceptable for a demo; production
  would use Postgres.
