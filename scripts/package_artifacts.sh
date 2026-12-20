#!/usr/bin/env bash
# Packages the serving artifacts into one release tarball.
# Usage: scripts/package_artifacts.sh ART_DIR OUT_TARBALL
# Contents: quickcommerce/ (without the raw simulator logs in sim/), catalog/, and the ESCI reports
# (esci/*.json, esci/*.md; the UI shows them). Fails if anything is missing or the tarball reaches
# GitHub's 2 GiB release-asset limit. Globs are expanded inside ART_DIR, not the caller's directory.
set -euo pipefail
ART=$1; OUT=$(realpath -m "$2")
LIMIT=$((2 * 1024 * 1024 * 1024))
for d in quickcommerce catalog esci; do
  [ -d "$ART/$d" ] || { echo "error: $ART/$d is missing" >&2; exit 1; }
done
cd "$ART"
shopt -s nullglob
reports=(esci/*.json esci/*.md)
[ ${#reports[@]} -gt 0 ] || { echo "error: no reports in $ART/esci" >&2; exit 1; }
tar --exclude=quickcommerce/sim -czf "$OUT" quickcommerce catalog "${reports[@]}"
size=$(stat -c %s "$OUT")
echo "packaged $OUT: $size bytes, ${#reports[@]} ESCI reports"
[ "$size" -lt "$LIMIT" ] || { echo "error: $size bytes reaches the 2 GiB asset limit" >&2; exit 1; }
sha256sum "$OUT"
