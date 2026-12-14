"""Score a docs2md run over the whole Omni Parse Bench PDF set, per suite.

usage: opb_suite_score.py <run_dir> <opb_root>

`<run_dir>` holds `md/<page_id>.md` and `blk/<page_id>.json` (one page each,
written by `docs2md --blocks`).  Prints the official headline, then one row per
suite with its families, then the weakest suites first — what to optimize next.

The metric is the one `scripts/opb48_eval.sh` uses (`benchmark.load` +
`metric.summarize`, markdown rendered with `markdown.to_html`).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from omni_parse_bench import benchmark
from omni_parse_bench import score as opb_score
from omni_parse_bench.markdown import to_html
from omni_parse_bench.metric import summarize

run, root = Path(sys.argv[1]), sys.argv[2]
_, pages, tests_by_page = benchmark.load(root)
suite_of = {p.page_id: p.suite for p in pages}

by_suite = defaultdict(lambda: ([], []))
vs, page_tests = [], []
for jf in sorted((run / "blk").glob("*.json")):
    pid = jf.name[:-5]
    if pid not in tests_by_page:
        continue
    blocks = json.loads(jf.read_text())["pages"][0]["blocks"]
    md = (run / "md" / f"{pid}.md").read_text()
    out = {"html": to_html(md), "blocks": blocks}
    tests = tests_by_page[pid]
    got = opb_score(out, tests)
    vs.extend(got)
    page_tests.extend(tests)
    s = suite_of.get(pid, "?")
    by_suite[s][0].extend(got)
    by_suite[s][1].extend(tests)

h = summarize(vs, page_tests)["headline"]
print(f"scored {len({j.name for j in (run / 'blk').glob('*.json')})} pages, "
      f"{sum(f['tests'] for f in h['families'].values())} tests")
print("  overall={:.4f} ".format(h["score"]) +
      " ".join(f"{k}={v['score']:.4f}" for k, v in h["families"].items()))

rows = []
for suite, (svs, sts) in by_suite.items():
    sh = summarize(svs, sts)["headline"]
    fam = sh["families"]
    rows.append((suite, sh["score"], len({v.id.split(':')[0] for v in svs}) or 0,
                 fam, len(sts)))
rows.sort(key=lambda r: r[1])
print(f"\n{'suite':24}{'score':>8}{'tests':>8}   families")
for suite, score, npages, fam, ntests in rows:
    detail = " ".join(f"{k}={v['score']:.3f}" for k, v in fam.items())
    print(f"{suite:24}{score:>8.4f}{ntests:>8}   {detail}")
