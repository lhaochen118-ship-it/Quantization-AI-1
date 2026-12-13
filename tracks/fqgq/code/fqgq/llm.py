"""B2-01 (Qwen2.5-0.5B single-block micro-pilot) — NOT BUILT.

Per PREREG fqgq-prereg-v1 and the V0.4 plan, GPU work for Branch B is allowed only after B-G2 PASS. B1-01/B-G2
evaluated FAIL on 2026-12-13 (state/evidence/B1-01.json), which prunes B2-01..B5-01. The protocol is frozen in
PREREG.md §B2-01 so that a future owner-approved new hypothesis can be built against it; this module refuses to run so
that the orchestrator can never spend GPU time on a pruned node (jobs.py also gates it on selections["B-G2.pass"])."""
import os
import sys


def run_b2(cfg, out):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "shared"))
    import lmio
    lmio.fail("B2-01 blocked: B-G2 FAIL (Branch B pruned before GPU); GPU implementation intentionally not built")
