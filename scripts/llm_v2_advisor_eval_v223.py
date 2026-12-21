"""Opt-in evaluation of the experimental advisor flow ``llm-strategy-v2.23`` on human cases.

The same runner as ``llm_v2_advisor_eval.py`` (manifest, best memory, blinding, resume, retry,
summary and comparison with the earlier rounds), driving ``advisors_v223`` instead of the v2.22
flow and writing to its own directory. The ``policyId`` in run.json also refuses to resume a
v2.22 directory with this script (and the reverse). Paid: three Claude calls or more per case.

    python3 scripts/llm_v2_advisor_eval_v223.py --dry-run     # prompts and blinding only, no call
    python3 scripts/llm_v2_advisor_eval_v223.py               # run or resume all 77 cases
    python3 scripts/llm_v2_advisor_eval_v223.py --report      # rebuild summary.json / report.md
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'backend', ROOT / 'scripts'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import llm_v2_advisor_eval as base  # noqa: E402
from agents.match3.llm_v2 import advisors_v223  # noqa: E402

DEFAULT_OUT = ROOT / 'output' / 'llm-v2-learning' / 'advisor-v223-high-20261221'


def main(argv=None, models=None):
    base.use_flow(advisors_v223, DEFAULT_OUT)
    return base.main(argv, models)


if __name__ == '__main__':
    raise SystemExit(main())
