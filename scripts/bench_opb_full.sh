#!/usr/bin/env bash
# docs2md on the full Omni Parse Bench, graded by the benchmark's own harness
# (`opb grade`, omni-parse-bench 1.7.x) against a **pinned dataset commit**.
#
# The headline is the mean of the text, tables and layout families, the same
# number the dataset's README publishes for other systems.
#
# Requirements (checked, not assumed):
#   * $OPB_DATASET  the dataset folder: manifest.parquet, gold/, pages/
#                   (e.g. `huggingface-cli download datalab-to/omni_parse_bench
#                   --repo-type dataset --revision d70182b9 --local-dir /tmp/opb_d701`)
#   * $OPB_PY       python >= 3.12 with `omni-parse-bench==1.7.*[benchmark]`,
#                   pymupdf and pillow (the PNG pages are wrapped into PDFs)
#   * the docs2md binary (default target/release/docs2md)
#
# Usage:
#   scripts/bench_opb_full.sh [--dataset DIR] [--python PY] [--binary BIN]
#                             [--work DIR] [--jobs N] [--reuse DIR]
#
#   --reuse DIR   skip the conversion and read an earlier run's md/ + blk/
set -euo pipefail
cd "$(dirname "$0")/.."

DATASET="${OPB_DATASET:-/tmp/opb_d701}"
PY="${OPB_PY:-/tmp/opb17/bin/python}"
BIN="${BIN:-target/release/docs2md}"
WORK="${WORK:-/tmp/opb-full-run}"
JOBS="${JOBS:-8}"
REUSE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --dataset) DATASET="$2"; shift ;;
    --python) PY="$2"; shift ;;
    --binary) BIN="$2"; shift ;;
    --work) WORK="$2"; shift ;;
    --jobs) JOBS="$2"; shift ;;
    --reuse) REUSE="$2"; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

[ -f "$DATASET/manifest.parquet" ] || { echo "error: no manifest.parquet in $DATASET" >&2; exit 2; }
[ -d "$DATASET/gold" ] || { echo "error: no gold/ in $DATASET" >&2; exit 2; }
[ -x "$PY" ] || { echo "error: $PY not executable (needs omni-parse-bench 1.7 + pymupdf)" >&2; exit 2; }
[ -x "$BIN" ] || { echo "error: $BIN not built (cargo build --release)" >&2; exit 2; }
BIN="$(cd "$(dirname "$BIN")" && pwd)/$(basename "$BIN")"

if [ -z "$REUSE" ]; then
  mkdir -p "$WORK/md" "$WORK/blk" "$WORK/png-pdf"
  echo "[1/4] page list and PNG pages as PDFs"
  "$PY" - "$DATASET" "$WORK" <<'PY'
import io, os, sys
import pyarrow.parquet as pq
dataset, work = sys.argv[1], sys.argv[2]
rows = pq.read_table(os.path.join(dataset, "manifest.parquet")).to_pylist()
lines = []
need_png = [r for r in rows if r["doc_path"].lower().endswith(".png")]
# Only the pages not wrapped yet need pymupdf (a re-run into the same work
# dir reuses the earlier PDFs, so the harness python needs no pymupdf then).
todo = [r for r in need_png
        if not os.path.exists(os.path.join(work, "png-pdf", f"{r['page_id']}.pdf"))]
if todo:
    import pymupdf
    from PIL import Image
    for r in todo:
        dst = os.path.join(work, "png-pdf", f"{r['page_id']}.pdf")
        im = Image.open(os.path.join(dataset, r["doc_path"])); im.load()
        buf = io.BytesIO(); im.convert("RGB").save(buf, format="JPEG", quality=95)
        w, h = im.size
        pdf = pymupdf.open(); page = pdf.new_page(width=w * 0.75, height=h * 0.75)
        page.insert_image(pymupdf.Rect(0, 0, w * 0.75, h * 0.75), stream=buf.getvalue())
        pdf.save(dst); pdf.close()
for r in rows:
    path = (os.path.join(work, "png-pdf", f"{r['page_id']}.pdf")
            if r["doc_path"].lower().endswith(".png") else os.path.join(dataset, r["doc_path"]))
    lines.append(f"{r['page_id']}\t{path}")
open(os.path.join(work, "pages.tsv"), "w").write("\n".join(lines) + "\n")
print(f"  {len(rows)} pages ({len(need_png)} wrapped from PNG)")
PY

  echo "[2/4] docs2md over every page (jobs=$JOBS)"
  run_one() {
    pid="$1"; path="$2"
    "$BIN" --no-markers -o "$WORK/md/$pid.md" --blocks "$WORK/blk/$pid.json" "$path" >/dev/null 2>&1 \
      || echo "FAIL $pid" >&2
  }
  export -f run_one
  export WORK BIN
  sed 's/\t/ /' "$WORK/pages.tsv" | xargs -P "$JOBS" -r -n 2 bash -c 'run_one "$@"' _
else
  WORK="$REUSE"
  echo "[1-2/4] reusing $WORK"
fi

echo "[3/4] predictions/<page_id>.json (the harness's own output shape)"
"$PY" - "$DATASET" "$WORK" <<'PY'
import json, os, sys
import pyarrow.parquet as pq
from omni_parse_bench.markdown import to_html
dataset, work = sys.argv[1], sys.argv[2]
rows = pq.read_table(os.path.join(dataset, "manifest.parquet")).to_pylist()
out = os.path.join(work, "run", "predictions")
os.makedirs(out, exist_ok=True)
n = 0
for r in rows:
    pid = r["page_id"]
    mdp = os.path.join(work, "md", f"{pid}.md")
    if not os.path.exists(mdp):
        continue
    bjp = os.path.join(work, "blk", f"{pid}.json")
    blocks = json.load(open(bjp))["pages"][0]["blocks"] if os.path.exists(bjp) else []
    with open(os.path.join(out, f"{pid}.json"), "w") as fh:
        json.dump({"pages": [{"html": to_html(open(mdp).read()), "blocks": blocks}]}, fh)
    n += 1
print(f"  {n} predictions")
PY

echo "[4/4] grading with opb (dataset $(basename "$DATASET"))"
"$PY" -m omni_parse_bench.cli grade "$WORK/run" --dataset "$DATASET" >/dev/null 2>&1 \
  || "$(dirname "$PY")/opb" grade "$WORK/run" --dataset "$DATASET" >/dev/null
"$PY" - "$WORK/run" <<'PY'
import json, sys
d = json.load(open(sys.argv[1] + "/unit_tests/summary.json"))
fam = d["families"]
print(f"  docs2md  headline={100 * d['headline']:.1f}"
      f"  text={100 * fam['text']['score']:.1f}"
      f"  tables={100 * fam['tables']['score']:.1f}"
      f"  layout={100 * fam['layout']['score']:.1f}"
      f"  (coverage {d['coverage']:.3f}, {d['rows']} rows)")
PY
