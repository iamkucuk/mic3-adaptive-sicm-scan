#!/usr/bin/env bash
# Build summary.tex and summary.pdf from ../SUMMARY_2PAGE.md using pandoc + latexmk.
# Single text source: edit ../SUMMARY_2PAGE.md and re-run this script.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

SRC="../SUMMARY_2PAGE.md"
TEX="summary.tex"
PDF="summary.pdf"
LOG="summary.log"

if [[ ! -f "$SRC" ]]; then
  echo "ERROR: Missing source file $SRC" >&2
  exit 1
fi

echo "==> Generating $TEX from $SRC via pandoc"
pandoc "$SRC" \
  --from=markdown \
  --to=latex \
  --standalone \
  --template=summary_template.tex \
  --lua-filter=summary_filter.lua \
  --output="$TEX"

echo "==> Building $PDF via latexmk (pdflatex)"
latexmk -pdf -interaction=nonstopmode -halt-on-error -f "$TEX"

echo "==> Checking number parity ($SRC vs $TEX)"
python3 check_numbers.py "$SRC" "$TEX"

echo "==> Checking page count and A4 paper size"
PAGES="$(pdfinfo "$PDF" | awk '/^Pages:/ {print $2}')"
SIZE="$(pdfinfo "$PDF" | awk -F': +' '/^Page size:/ {print $2}')"
echo "Pages: $PAGES | Page size: $SIZE"
if [[ -z "$PAGES" || "$PAGES" -lt 1 || "$PAGES" -gt 2 ]]; then
  echo "ERROR: Expected 1-2 pages, got $PAGES" >&2
  exit 1
fi
if [[ "$SIZE" != *"A4"* ]]; then
  echo "ERROR: Expected A4 page size, got: $SIZE" >&2
  exit 1
fi

echo "==> Checking Overfull hbox warnings > 1.0 pt in $LOG"
python3 - "$LOG" <<'PY'
import re, sys
log_text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
bad = []
all_oh = []
for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)[^\n]*", log_text):
    pt = float(m.group(1))
    all_oh.append((pt, m.group(0)))
    if pt > 1.0:
        bad.append((pt, m.group(0)))
print(f"Overfull hbox total: {len(all_oh)}, over 1.0 pt: {len(bad)}")
for pt, line in bad:
    print("  FAIL:", line, file=sys.stderr)
if bad:
    sys.exit(1)
PY

echo "==> Build succeeded: $HERE/$PDF"
