#!/usr/bin/env bash
# docs2md on the opendataloader-bench corpus (200 PDFs), scored by its own
# evaluator: Overall / Reading Order (NID) / Tables (TEDS) / Headings (MHS).
#
# The bench scores markdown structure, so the numbers compare like for like
# with the engines in its README (opendataloader, docling, marker, …) and with
# pdf-inspector's published row.
#
# Requirements (checked, not assumed):
#   * $ODL_BENCH   a clone of github.com/opendataloader-project/opendataloader-bench
#                  with `pdfs/` and `ground-truth/` populated (git lfs pull)
#   * $PY          a python with `uv` available (the bench runs on 3.13)
#   * the docs2md binary (default target/release/docs2md)
#
# Usage:
#   scripts/bench_opendataloader.sh [--binary <path>] [--out <dir>] [--jobs N]
set -euo pipefail
cd "$(dirname "$0")/.."

ODL_BENCH="${ODL_BENCH:-/tmp/odl-bench}"
UV="${UV:-$(command -v uv || true)}"
BIN="${BIN:-target/release/docs2md}"
JOBS="${JOBS:-4}"

while [ $# -gt 0 ]; do
  case "$1" in
    --binary) BIN="$2"; shift ;;
    --jobs) JOBS="$2"; shift ;;
    --out) ODL_BENCH="$2"; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

[ -d "$ODL_BENCH/pdfs" ] || { echo "error: no $ODL_BENCH/pdfs (set ODL_BENCH)" >&2; exit 2; }
[ -d "$ODL_BENCH/ground-truth/markdown" ] || { echo "error: no ground truth in $ODL_BENCH" >&2; exit 2; }
[ -x "$BIN" ] || { echo "error: $BIN not built (cargo build --release)" >&2; exit 2; }
[ -n "$UV" ] || { echo "error: uv not found (pip install uv)" >&2; exit 2; }

OUT="$ODL_BENCH/prediction/docs2md"
MD="$OUT/markdown"
mkdir -p "$MD"
BIN="$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")"

echo "[1/3] docs2md over $(ls "$ODL_BENCH"/pdfs/*.pdf | wc -l) PDFs (jobs=$JOBS)"
: > "$OUT/timings.tsv"
run_one() {
  f="$1"
  b="$(basename "$f" .pdf)"
  s=$(date +%s%N)
  "$BIN" --no-markers -o "$MD/$b.md" "$f" >/dev/null 2>&1 || echo "FAIL $b" >&2
  e=$(date +%s%N)
  printf '%s\t%d\n' "$b" $(( (e - s) / 1000000 )) >> "$OUT/timings.tsv"
}
export -f run_one
export MD BIN OUT
ls "$ODL_BENCH"/pdfs/*.pdf | xargs -P "$JOBS" -I{} bash -c 'run_one "$@"' _ {}

echo "[2/3] summary.json (speed is one process per document, summed)"
"$UV" run --quiet --python 3.12 python - "$OUT" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
rows = [l.split("\t") for l in (out / "timings.tsv").read_text().splitlines() if l]
ms = [int(r[1]) for r in rows]
total = sum(ms) / 1000.0
(out / "summary.json").write_text(json.dumps({
    "engine_name": "docs2md",
    "engine_version": "0.4.1 (pure Rust: pdfium + L0 text + Indra L1 + VLM L2)",
    "processor": "x86_64",
    "document_count": len(rows),
    "total_elapsed": round(total, 3),
    "elapsed_per_doc": round(total / max(len(rows), 1), 4),
    "date": "2026-12-11",
    "note": "per-document wall clock of one docs2md process, summed",
}, indent=4))
PY

echo "[3/3] scoring with the bench's own evaluator"
cd "$ODL_BENCH"
"$UV" run --quiet python - <<'PY'
import sys, json
sys.path.insert(0, "src")
from evaluator import run
run("ground-truth/markdown", "prediction", "evaluation.json", target_engine="docs2md")
d = json.load(open("prediction/docs2md/evaluation.json"))
s = d["metrics"]["score"]
print(f"  docs2md  overall={s.get('overall_mean', 0):.4f}"
      f"  NID={s.get('nid_mean', 0):.4f}"
      f"  TEDS={s.get('teds_mean', 0):.4f}"
      f"  MHS={s.get('mhs_mean', 0):.4f}"
      f"  speed={d.get('summary', {}).get('elapsed_per_doc')} s/doc")
PY
