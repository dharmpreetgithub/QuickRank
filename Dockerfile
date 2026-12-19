# syntax=docker/dockerfile:1
FROM python:3.13-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY quickrank ./quickrank
COPY scripts ./scripts
RUN useradd --create-home --uid 10001 app && mkdir -p /data && chown app /data
USER app
ENV QR_ARTIFACTS=/data
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=2s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz',timeout=2).status==200 else 1)"
# 2 workers: each holds its own copy of the indexes (~tens of MB); inventory events must then be
# fanned out to every worker (see docs/DESIGN.md, "scaling out").
CMD ["uvicorn", "quickrank.serving.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
