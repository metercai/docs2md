#!/usr/bin/env bash
# OPB-48 quality gate: run docs2md over the 48 PDF pages of the Omni Parse Bench
# subset and score them with the official metric (omni_parse_bench), printing
# the four families and checking the roadmap gates.
#
# The gate thresholds are the ones in
# `.hermes/plans/2026-12-09-quality-latency-roadmap.md` (Phase Q):
#
#   overall >= 0.645   text >= 0.555 (no-regression floor)   tables >= 0.50   layout >= 0.88
#
# `text` is a floor, not a target: the +0.01 text expectation came from the
# scoped layer fusion (I1-b), which measured 0 on this benchmark (every L1 page
# here carries a table, so no page is fused).
#
# With no thresholds (--no-gate) it only reports, for A/B runs.
#
# Requirements (all environment-specific, so they are checked, not assumed):
#   * $OPB_ROOT            the Omni Parse Bench dataset (default /home/ubuntu/opb)
#   * $OPB_VENV_PY         python with omni_parse_bench + pypdfium2
#                          (default /tmp/opb-venv/bin/python)
#   * $OPB_IDS             JSON list of the 48 page ids (default /tmp/opb48_ids.json)
#   * $OPB_LIST            JSON list of {page_id, path} entries (default /tmp/opb66_pdf.json)
#   * libpdfium.so         found via PDFIUM_LIB_PATH / next to the binary / target/pdfium
#
# Usage:
#   scripts/opb48_eval.sh [--no-gate] [--binary <path>] [--config <path>] [--out <dir>]
set -euo pipefail
cd "$(dirname "$0")/.."

OPB_ROOT="${OPB_ROOT:-/home/ubuntu/opb}"
PY="${OPB_VENV_PY:-/tmp/opb-venv/bin/python}"
IDS="${OPB_IDS:-/tmp/opb48_ids.json}"
LIST="${OPB_LIST:-/tmp/opb66_pdf.json}"
BIN="target/release/docs2md"
CFG=""
OUT="target/opb48-run"
GATE=1

while [ $# -gt 0 ]; do
  case "$1" in
    --no-gate) GATE=0 ;;
    --binary) BIN="$2"; shift ;;
    --config) CFG="$2"; shift ;;
    --out) OUT="$2"; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

for f in "$IDS" "$LIST"; do
  [ -f "$f" ] || { echo "error: missing $f (see the header for the expected layout)" >&2; exit 2; }
done
[ -x "$PY" ] || { echo "error: $PY not executable (set OPB_VENV_PY)" >&2; exit 2; }
[ -x "$BIN" ] || { echo "error: $BIN not built (cargo build --release)" >&2; exit 2; }

mkdir -p "$OUT/md"
echo "[1/2] running docs2md over the OPB-48 pages"
CFG_ARGS=()
[ -n "$CFG" ] && CFG_ARGS=(-c "$CFG")
"$PY" - "$BIN" "$OUT" "$IDS" "$LIST" "${CFG_ARGS[@]}" <<'PY'
import json, os, subprocess, sys
bin_, out, ids, listf, *cfg = sys.argv[1:]
cfg = [a for a in cfg if a]
IDS = set(json.load(open(ids)))
rows = [r for r in json.load(open(listf)) if r["page_id"] in IDS and r["path"].lower().endswith(".pdf")]
for r in rows:
    pid = r["page_id"]
    subprocess.run(
        [bin_, *cfg, "--no-markers", "--pages", "1",
         "-o", f"{out}/md/{pid}.md", "--blocks", f"{out}/blocks-{pid}.json", r["path"]],
        check=True, capture_output=True,
    )
    b = json.load(open(f"{out}/blocks-{pid}.json"))["pages"][0]
    json.dump({"page_id": pid, "tier": b["tier"], "md_file": f"md/{pid}.md", "blocks": b["blocks"]},
              open(f"{out}/{pid}.json", "w"))
print(f"  {len(rows)} pages -> {out}")
PY

echo "[2/2] scoring with the official metric"
GATE="$GATE" "$PY" - "$OPB_ROOT" "$OUT" "$IDS" <<'PY'
import json, os, sys
from pathlib import Path
from omni_parse_bench import benchmark
from omni_parse_bench import score as opb_score
from omni_parse_bench.markdown import to_html
from omni_parse_bench.metric import summarize

root, out, ids = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
IDS = set(json.load(open(ids)))
_, _, tests_by_page = benchmark.load(root)
vs, seen = [], []
for jf in sorted(out.glob("*.json")):
    if jf.name.startswith("blocks-"):
        continue
    r = json.loads(jf.read_text())
    pid = r["page_id"]
    if pid not in IDS or pid not in tests_by_page:
        continue
    md = (out / r["md_file"]).read_text()
    vs.extend(opb_score({"html": to_html(md), "blocks": r.get("blocks") or []}, tests_by_page[pid]))
    seen.append(pid)
h = summarize(vs, [t for pid in seen for t in tests_by_page[pid]])["headline"]
fam = h["families"]
sc = lambda k: fam[k]["score"]
print(f"  overall={h['score']:.4f} text={sc('text'):.4f} tables={sc('tables'):.4f} layout={sc('layout'):.4f} "
      f"(pages={len(seen)}, tests={sum(fam[k]['tests'] for k in fam)})")
gate = {
    "overall": 0.645, "text": 0.555, "tables": 0.50, "layout": 0.88,
}
if os.environ.get("GATE") == "1":
    got = {"overall": h["score"], "text": sc("text"), "tables": sc("tables"), "layout": sc("layout")}
    bad = [(k, got[k], v) for k, v in gate.items() if got[k] < v]
    if bad:
        print("  GATE FAIL: " + ", ".join(f"{k} {got:.4f} < {want}" for k, got, want in bad))
        sys.exit(1)
    print("  GATE PASS (overall/text/tables/layout all at or above the Phase Q thresholds)")
PY
