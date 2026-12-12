# Z02 gate G0R — state reconciled: **PASS**

Job W1-01 Z02. Its dependency, W0-01 Z00, passed G0 (`runs/Z00/20261212T142037Z/gate_evidence.json`). Thresholds follow V0.2.

| Criterion | Result | Evidence |
|---|---|---|
| TC-Z02-01: every snapshot file is accounted for as read, skipped or unreadable | PASS | `read_manifest.csv`: 43/43 snapshot files are marked read; all hashes were re-verified against Z00 and none changed. A further 10 repo-root and Z00 files are listed: 2 zip archives skipped (with reason), 8 read. Unreadable: 0. |
| TC-Z02-02: every claimed run is matched to config, commit, logs, metrics, raw outputs and checkpoints; no exit code is taken as a PASS | PASS | Only 3 CPU toy runs and 18 unit tests exist. All reproduce here: the toy outputs are bitwise sha256-identical and 18/18 unit tests pass. The ledger records the missing items: the toy runs' commit, logs and environment. No GPU or LLM run is claimed anywhere. |
| TC-Z02-03: the DAG is acyclic and unresolved edges are marked | PASS | `reconciled_dag.json`: the V3.1 graphs (45/50/53/148 nodes; 382 edges including dispatch edges) and the V0.2 graph (24 nodes) are all acyclic, with 0 missing parents and 0 duplicate IDs. All 18 consistency checks pass. Six unresolved or external edges are marked, and stale nodes are listed (none). |
| TC-Z02-04: negative evidence is preserved | PASS | `historical_evidence_ledger.csv` has 241 rows: 2 NEGATIVE_TOY, 1 MIXED, 1 INCONCLUSIVE, 1 NON_CAUSAL, 1 ORACLE_UPPER_BOUND, 3 PARTIAL_NOT_PASS, 149 NOT_RUN, 15 MISSING and 29 PLAN_ESTIMATE. Nothing was overwritten. |
| Gate: every historical claim carries an evidence label and provenance | PASS | Every ledger row has an `evidence_type` of toy_cpu, unit_test, plan_estimate or none, plus a status label. Rows backed by a file give its path and sha256. |
| Gate: state conflicts are documented | PASS | 12 conflicts (SC-01 to SC-12) in `reconciled_dag.json` and RESEARCH_STATE_V02 §6. |

**Caveat.** The PASS means only that the *state is reconciled*. It is not evidence that any method works.

**Missing records.** The V3, V9 and V17 historical records that V0.2 asks Z02 to reconcile do **not exist** in the repository or in either archive. They are recorded as MISSING. If they turn up later, Z02 must be re-opened.

**Structural note.** In the V0.2 job matrix, G0R has no descendants.
