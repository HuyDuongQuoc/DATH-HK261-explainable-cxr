#!/usr/bin/env bash
# Read-only URA paper checks. Usage: run_checks.sh [--offline] [path/to/main.tex]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONLINE=1
TEX=docs/tex/paper/main.tex
for arg in "$@"; do
  case "$arg" in
    --offline) ONLINE=0 ;;
    *) TEX="$arg" ;;
  esac
done
PY="$HERE/.venv/bin/python"
if [ ! -x "$PY" ]; then
  python3 -m venv "$HERE/.venv"
  "$PY" -m pip install -q -r "$HERE/scripts/requirements.txt"
fi
OUT="$HERE/reports/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
S="$HERE/scripts"

"$PY" "$S/bibitems_to_bib.py" "$TEX" --out "$OUT/refs.bib"
"$PY" "$S/paper_lint.py" "$TEX" --out "$OUT/lint.md"
"$PY" "$S/audit_bibtex.py" "$OUT/refs.bib" --out-dir "$OUT/audit" || true
if [ "$ONLINE" = 1 ]; then
  "$PY" "$S/verify_metadata.py" "$OUT/refs.bib" --online --search-titles \
      --cache-dir "$HERE/reports/cache" --out-dir "$OUT/metadata" || true
  "$PY" "$S/check_updates.py" "$OUT/refs.bib" --online \
      --cache-dir "$HERE/reports/cache" --out-dir "$OUT/updates" || true
fi
echo "Reports: $OUT"
