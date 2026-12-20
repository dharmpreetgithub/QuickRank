# syntax=docker/dockerfile:1.7
# QuickRank service image.
#
# Model artifacts are NOT built inside the image build (training takes ~40 min). They come from one of:
#   1. ARTIFACTS_URL build-arg: a .tar.gz published by .github/workflows/artifacts.yml (GitHub Release);
#   2. a volume mounted at /data at run time (docker compose does this);
#   3. ARTIFACTS_URL empty + QR_BOOTSTRAP=quick: a small simulated world is built on first start (~2 min),
#      so the container always comes up with a working demo even with no release published.
FROM python:3.13-slim AS runtime
# links the GHCR package to this repository (required for the workflow token to create and publish it)
LABEL org.opencontainers.image.source="https://github.com/dharmpreetgithub/QuickRank" \
      org.opencontainers.image.description="QuickRank: stock-aware product search (FastAPI, LightGBM, FAISS)"
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 QR_ARTIFACTS=/data/quickcommerce QR_CATALOG_ARTIFACTS=/data/catalog
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN (pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0 || pip install torch==2.16.0) \
    && grep -v '^torch' requirements.txt > /tmp/req.txt && pip install -r /tmp/req.txt
COPY quickrank ./quickrank
COPY scripts ./scripts
# Hugging Face Spaces runs containers as uid 1000; create it before the download so the 1.4 GB
# bundle is written as that user (a later `chown -R` would copy it into a second layer).
RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown app /data /app
USER app
ARG ARTIFACTS_URL="https://github.com/dharmpreetgithub/QuickRank/releases/download/artifacts-v2/quickrank-artifacts.tar.gz"
# A missing release is not fatal: the entrypoint then bootstraps a small simulated world instead.
RUN if [ -n "$ARTIFACTS_URL" ]; then \
      (curl -fsSL "$ARTIFACTS_URL" | tar -xz -C /data && ls -la /data) \
      || echo "artifacts not downloaded from $ARTIFACTS_URL; will bootstrap at start"; fi
EXPOSE 7860
HEALTHCHECK --interval=15s --timeout=3s --start-period=300s --retries=3 \
  CMD curl -fsS http://127.0.0.1:${PORT:-7860}/healthz || exit 1
CMD ["sh", "scripts/entrypoint.sh"]
