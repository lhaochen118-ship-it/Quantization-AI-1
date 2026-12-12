# Z02 report (V0.2 evidence contract)

**Question.** Is the repository and handoff state reconciled? Does every historical claim carry an evidence label and provenance?

**Method.**
- Read all 43 snapshot files and the repo-root plan files (`read_manifest.csv`).
- Re-ran the 3 toy scripts and the 18 scheduler unit tests from scratch copies with `python -I`.
- Parsed all graphs with `scripts/dag_audit.py`.
- Built the ledger and the reconciled DAG with `scripts/build_z02.py`.

**Test cases.** TC-Z02-01 to TC-Z02-04: see `Z02_GATE.md`.

**Results.**
- No GPU or LLM run exists or is claimed.
- The toy outputs and unit tests reproduce exactly.
- All graphs are acyclic.
- 12 state conflicts are documented.
- The V3, V9 and V17 records are missing.

Full detail is in `RESEARCH_STATE_V02.md`.

**Failure analysis.** No criterion failed. Remaining risks:
- the missing V3/V9/V17 records;
- the unaudited origin branch `claude/hopeful-knuth-68qyvp`.

**Decision.** G0R PASS.

**Raw logs.** In `repro/`:
- `scheduler_unit_tests_rerun.log`
- `dag_audit_stdout.txt`
- the pdftotext extracts
- `V3_pdf_coverage.txt`
