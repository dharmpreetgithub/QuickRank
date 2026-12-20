#!/bin/sh
# Container entrypoint: make sure artifacts exist, generate a JWT secret if none is configured, start uvicorn.
set -eu
if [ ! -f "$QR_ARTIFACTS/quickrank.db" ]; then
  if [ "${QR_BOOTSTRAP:-quick}" = "quick" ]; then
    echo "no simulator artifacts found in $QR_ARTIFACTS; building a small world (--quick)"
    python -m quickrank.pipeline --out "$QR_ARTIFACTS" --quick
  else
    echo "no artifacts in $QR_ARTIFACTS and QR_BOOTSTRAP is not 'quick'" >&2; exit 1
  fi
fi
if [ ! -f "${QR_CATALOG_ARTIFACTS:-/nonexistent}/faiss_ivf.index" ]; then
  echo "catalog artifacts not present; the real-catalog tab will be disabled"
  unset QR_CATALOG_ARTIFACTS
fi
if [ -z "${QR_JWT_SECRET:-}" ]; then
  # tokens are only valid for this process's lifetime; fine for a demo, set a real secret in production
  QR_JWT_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
  export QR_JWT_SECRET QR_JWT_SECRET_GENERATED=1
fi
exec uvicorn quickrank.serving.app:create_app --factory --host 0.0.0.0 --port "${PORT:-7860}" \
     --workers 1 --no-access-log --timeout-graceful-shutdown 10 \
     --proxy-headers --forwarded-allow-ips="${QR_TRUSTED_PROXIES:-*}"
