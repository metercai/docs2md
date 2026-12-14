"""Score a docs2md run over the OPB math suite with the official metric.

usage: score_math.py <run_dir> <opb_root> [--detail]

<run_dir> holds md/<stem>.md and blk/<stem>.json (one page each).  Prints the
overall headline plus a math-only score: the `present` tests whose args carry a
`latex` equation (what omni_parse_bench compares through KaTeX).
"""
import sys
from pathlib import Path

import json

from omni_parse_bench import benchmark, runners
from omni_parse_bench import score as opb_score
from omni_parse_bench.markdown import to_html
from omni_parse_bench.metric import summarize

def latex_of(t):
    """The equation a test compares, when it is a `present` test over LaTeX content."""
    return getattr(t.params, "content", None).latex if isinstance(getattr(t.params, "content", None), runners.Latex) else ""


run, root = Path(sys.argv[1]), sys.argv[2]
detail = "--detail" in sys.argv

_, _, tests_by_page = benchmark.load(root)
vs, page_tests, fails = [], [], []
for jf in sorted((run / "blk").glob("*.json")):
    stem = jf.name[:-5]
    if stem not in tests_by_page:
        continue
    blocks = json.loads(jf.read_text())["pages"][0]["blocks"]
    md = (run / "md" / f"{stem}.md").read_text()
    out = {"html": to_html(md), "blocks": blocks}
    tests = tests_by_page[stem]
    got = opb_score(out, tests)
    for t, v in zip(tests, got):
        if v.result != "pass" and latex_of(t):
            fails.append((stem, latex_of(t), v.why[:120]))
    vs.extend(got)
    page_tests.extend(tests)

h = summarize(vs, page_tests)["headline"]
print(f"pages={len(list((run / 'blk').glob('*.json')))} overall={h['score']:.4f} " +
      " ".join(f"{k}={v['score']:.4f}" for k, v in h['families'].items()) +
      f" tests={sum(f['tests'] for f in h['families'].values())}")

math_vs = [v for v, t in zip(vs, page_tests) if latex_of(t)]
if math_vs:
    ok = sum(1 for v in math_vs if v.result == "pass")
    print(f"math: {ok}/{len(math_vs)} = {ok / len(math_vs):.4f}")
if detail:
    for pid, latex, why in fails[:60]:
        print(f"  FAIL {pid}: {latex!r} -> {why}")
