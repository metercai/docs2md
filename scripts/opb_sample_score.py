"""Score a docs2md sample run against an OPB dataset, per suite (fast A/B).

usage: opb_sample_score.py <run_dir> <opb_root> [baseline_run_dir]

<run_dir> holds md/<page_id>.md and blk/<page_id>.json. With a baseline dir it
prints the paired delta (same pages, same tests) instead of only the scores.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from omni_parse_bench.markdown import to_html
from omni_parse_bench import benchmark
from omni_parse_bench.scorers import unit_tests as ut


def load(run: Path, root: str):
    b = benchmark.default(root)
    rows_pages = b.rows()
    suite = {p.page_id: p.suite for p in rows_pages}
    tbp = {p.page_id: ut.gold(p) for p in rows_pages}
    per = defaultdict(lambda: [0, 0])
    total = defaultdict(lambda: [0, 0])
    rows = {}
    for bj in sorted((run / "blk").glob("*.json")):
        pid = bj.name[:-5]
        if pid not in tbp:
            continue
        md = run / "md" / f"{pid}.md"
        if not md.exists():
            continue
        out = {"html": to_html(md.read_text()),
               "blocks": json.loads(bj.read_text())["pages"][0]["blocks"]}
        for i, v in enumerate(ut.score(out, tbp[pid])):
            ok = v.result == "pass"
            s = suite.get(pid, "?")
            per[s][0] += ok
            per[s][1] += 1
            total["all"][0] += ok
            total["all"][1] += 1
            rows[(pid, i)] = ok
    return per, total, rows


run, root = Path(sys.argv[1]), sys.argv[2]
per, total, rows = load(run, root)
print(f"{'suite':24}{'pass':>7}{'tests':>8}{'rate':>8}")
for s in sorted(per, key=lambda k: per[k][0] / max(per[k][1], 1)):
    p, t = per[s]
    print(f"{s:24}{p:>7}{t:>8}{p / max(t, 1):>8.3f}")
p, t = total["all"]
print(f"{'TOTAL':24}{p:>7}{t:>8}{p / max(t, 1):>8.3f}")

if len(sys.argv) > 3:
    _, _, base_rows = load(Path(sys.argv[3]), root)
    keys = [k for k in rows if k in base_rows]
    bp = sum(1 for k in keys if base_rows[k])
    p2 = sum(1 for k in keys if rows[k])
    gain = sum(1 for k in keys if rows[k] and not base_rows[k])
    lost = sum(1 for k in keys if base_rows[k] and not rows[k])
    print(f"\nvs {sys.argv[3]} on the same {len(keys)} test(s):"
          f" {bp} -> {p2}  gain {gain}  lost {lost}  delta {p2 - bp:+d}")
