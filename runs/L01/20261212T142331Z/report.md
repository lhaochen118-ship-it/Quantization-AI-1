# L01 report (V0.2 evidence contract)

**Question.** Is the legacy CDQ/AKV/REQ evidence reproducible, or must it be downgraded? What is the one decisive falsification test for each track?

**Method.**
- Mapped each toy component (pair generation, loss, splits, seeds, solver, oracle, router) to file and line in `LEGACY_EVIDENCE_LEDGER.csv`.
- Re-executed each `toy_reference.py` with `python -I` from a scratch copy; the outputs are in `repro/`.
- `scripts/verify_toy_claims.py` checks every quoted number against the raw records and adds seed-level bootstrap CIs.

**Results.**
- Toy results reproduce for all three tracks: the sha256 values are bitwise identical.
- 36 of 36 quoted numbers match.
- Downgrades:
  - CDQ lattice benefit: inconclusive (1 of 20 seeds).
  - AKV: all results are non-causal synthetic; the anchor split is in-sample.
  - REQ: the oracle is an upper bound only; learned transfer is about 0, which is a negative result.
- No LLM evidence exists for any track.

**Decision.** L0 PASS. Three preregistered specs, L02, L03 and L04, are in `legacy_reproduction_specs.md`. They are not releasable until Z03 (G2) and Z04 (G3) pass.

**Logs.** `repro/02_AKV/stdout.txt` and `repro/03_REQ/stdout.txt` hold the toy stdout. The CDQ stdout is the rerun JSON itself.
