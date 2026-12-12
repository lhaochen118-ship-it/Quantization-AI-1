# RESEARCH_STATE_V02 — Repository state and historical evidence (Z02, W1-01, gate G0R)

Run: `runs/Z02/20261212T142331Z/`. Input: `runs/Z00/20261212T142037Z/` (G0 PASS), source commit `6811a8258d8230133ae14d53f558e0073ba013ef`, branch `claude/peaceful-gauss-34l8bh`. The snapshot was read only. I wrote no files into it. All 43 file hashes were re-checked against `source_inventory.csv` and none had changed.

## 1. Bottom line

- **No GPU or LLM experiment has ever run** for CDQ, AKV or REQ, or for anything in V0.2. No document claims otherwise. Every source says the opposite: V3.1 README says "No new GPU evidence"; `state_template.json` is all PENDING; `KE_HOACH_TRIEN_KHAI_V0.2.md` says "chưa có job nào được chạy" (no job has been run yet).
- **The only executed artifacts are:**
  1. Three CPU numpy toy scripts: `01_CDQ`, `02_AKV` and `03_REQ` `toy_reference.py` → `toy_results.json`.
  2. Scheduler unit tests: 13 + 5 = 18 tests.
- **Both reproduce exactly here.** I re-ran each toy script with `python -I` on a scratch copy (numpy 2.5.3, Python 3.13.18). The outputs are **byte-for-byte identical** to the archived `toy_results.json`, with the same sha256 and 0 differing leaves out of 135 / 22,177 / 560. The 18 scheduler tests pass on re-run.
- **All 36 numeric toy claims quoted in the plans match the raw toy outputs** at the precision they are quoted. One further claim is qualitative. See L01 `repro/toy_claim_verification.json`.
- **These are toy results only:**
  - None of them are LLM results.
  - The REQ "exchange gain" figures are oracle upper bounds, not something that can be deployed.
  - The AKV toy is non-causal.
- **Historical records are missing.** V0.2 asks Z02 to reconcile against "V3/V9/V17 historical records". These are **absent** from the repository commit and from both archives, and are recorded as MISSING. Seven handoff artifact classes are also missing (from Z00): handoff_report, findings, decisions, research_state, next_actions, gate_evidence_ledger and run_manifests.

## 2. Executed-run reconciliation (TC-Z02-02)

| Claimed run | Config | Source commit | Logs | Metrics / raw outputs | Checkpoint hash | Reconciled status |
|---|---|---|---|---|---|---|
| CDQ toy (`01_CDQ/toy_reference.py`) | Constants in script (seed 17, n=10000; 20 lattice seeds, 1024 codes) | none (archive sha256 only) | none archived | `toy_results.json` (per-seed rows) | n/a (no model) | REPRODUCED_TOY_CPU (bitwise) |
| AKV toy | Constants (30 seeds, 32 tokens, d=8, 64 anchors, bits 2/3/4) | none | none archived | `toy_results.json` (2160 raw rows) | n/a | REPRODUCED_TOY_CPU; NON_CAUSAL_DIAGNOSTIC_ONLY |
| REQ toy | Constants (20 seeds × corr {0, 0.5, 0.9}, split 900/200/300) | none | none archived | `toy_results.json` (60 rows) | n/a | REPRODUCED_TOY_CPU; oracle ≠ learned kept separate |
| Scheduler unit tests | `test_scheduler.py`, `test_priority_scheduler.py` | none | 2 logs | n/a | n/a | REPRODUCED_UNIT_TEST (logic only, no scientific content) |
| Any GPU / LLM run | — | — | — | — | — | **none claimed, none exist** |

I treated no process exit code as a scientific PASS. A successful toy run is labelled `toy_cpu`. A passing unit test validates only the readiness logic of the DAG.

## 3. DAG reconstruction (TC-Z02-03) — see `reconciled_dag.json`

| Graph | Nodes | Edges | Acyclic | Missing parents | Duplicate IDs | Same-wave edges |
|---|---|---|---|---|---|---|
| V3.1 CDQ `job_graph.csv` | 45 | 110 | yes | 0 | 0 | 73 |
| V3.1 AKV | 50 | 124 | yes | 0 | 0 | 73 |
| V3.1 REQ | 53 | 114 | yes | 0 | 0 | 78 |
| V3.1 `job_graph_all.csv` | 148 | 348 | yes | 0 | 0 | — |
| V3.1 PRIORITY_ALL (scientific + dispatch edges) | 148 | 382 | yes | 0 | 0 | — |
| V0.2 `RESEARCH_JOB_MATRIX_V0.2.csv` | 24 | 45 | yes | 0 | 0 | **0** |

**Consistency checks: 18/18 pass.**
- The per-track graphs are identical to their subsets of `job_graph_all.csv`.
- The base columns of PRIORITY_ALL are identical to `job_graph_all.csv`.
- Each PRIORITY_WAVE1 file is identical to the wave-1 subset of PRIORITY_ALL.
- The REQ DOT_1 and DOT_2 views partition the REQ graph exactly, and GATE_DOT_1_TO_DOT_2 lists exactly the direct wave-1 → wave-2 edges.
- There are no cross-track edges.
- The documented counts hold: 148 nodes; 45/50/53 per track; 69 families; 21 Type-1 nodes; 36 Type-2 wave-1 nodes; 91 wave-2 nodes.
- V0.2 has 24 jobs (5/7/6/6) and 109 test cases.
- The dependency table in the V0.2 PDF equals the CSV.

**Stale nodes: none.** Nothing has produced an output, so there is nothing to invalidate.

**Unresolved edges:**
- V0.2 Z02 → V3/V9/V17 records: missing target.
- L02/L03/L04 → Z03 (G2) and Z04 (G3): parents not yet run.
- The launch prompt points to an archive called `...Handoff_V3.zip`, which was renamed; the V3.1 archive is the one present.
- The provenance of the V2 toy runs is unresolved.

## 4. Current state of the V0.2 program

| Wave | Job | State |
|---|---|---|
| 0 | Z00 | PASS (`runs/Z00/20261212T142037Z`) |
| 0 | Z01, A00, B00, C00 | NOT_RUN (no run directory) |
| 1 | Z02 | this run — G0R PASS (see `Z02_GATE.md`) |
| 1 | L01 | parallel run `runs/L01/20261212T142331Z` (see its gate) |
| 1 | Z03, Z04, A01, B01, C01 | NOT_RUN |
| 2–3 | all | NOT_RUN; L02–L04 also wait on Z03 (G2) and Z04 (G3) |

V3.1 status: all 148 nodes are NOT_RUN and are superseded for execution by V0.2 (SC-01). E01, K01 and R01 are PARTIAL_NOT_PASS: toy evidence exists, but their full release criteria were never executed.

## 5. Negative, mixed and inconclusive evidence kept (TC-Z02-04)

All of the following are toy CPU results, not LLM evidence.

- **CDQ, mixed:** opposite-mode noise keeps a *higher* pair sign retention (0.8029 vs 0.6139) even though its differential MSE is worse.
- **CDQ, inconclusive:** the lattice benefit comes from 1 seed out of 20. The seed-bootstrap 95% CI for the differential-MSE delta is [−0.0150, 0.0000], which touches 0.
- **AKV, negative:** under shifted queries, separate fitting is worse than RTN (it wins in only 13 of 30 seeds). The advantage of coupled over separate shrinks from about 20% on held-out queries to 8.8% under shift.
- **AKV, non-causal:** the toy has no sequence, no seal and no residual window. Its anchor split is an in-sample fit. It has no direct joint-output control and no byte or encode-cost accounting.
- **REQ, negative:** the learned ridge router recovers 0% of oracle gain at correlation 0 and 0.5. At correlation 0.9 it recovers 0.66%, with a student-gain CI of [−0.29%, +0.75%]. The one-swap oracle gain of 14.5–31.8% is an **oracle upper bound only**.
- **Not run:** the extra E01 checks (graph PSD, offset invariance, finite differences, packing); all three novelty audits (CN, K08, R03N); 145 V3.1 nodes; 21 of the 24 V0.2 jobs.

## 6. State conflicts

There are 12 state conflicts, SC-01 to SC-12, listed in full in `reconciled_dag.json.state_conflicts`. The most important:

- **SC-01:** the V3.1 DAG is superseded by V0.2.
- **SC-02:** the V3.1 graphs have 224 same-wave edges, which V0.2's 70% rule does not allow.
- **SC-03:** the template marks nodes PENDING, but the plans say the toy scripts were "executed". Both are true: the toy scripts ran, but the nodes' full criteria were never met.
- **SC-04:** the V3/V9/V17 records are missing.
- **SC-09:** the plans assume a 96 GB BF16 GPU, but the available compute is Kaggle T4, fp16 only.
- **SC-10:** Z02 has no descendants in the V0.2 graph, and L02–L04 also wait on Z03 and Z04.
- **SC-11:** the V3.1 hyperparameter grids conflict with V0.2's ban on sweeps.
- **SC-12:** the origin branch `claude/hopeful-knuth-68qyvp` has not been audited.

## 7. Next actions (for the orchestrator)

1. Run Z03 (the baseline harness, which gates every model-level job) and Z01 → Z04 (novelty). Until both PASS, L02–L04 cannot be released.
2. If the V3/V9/V17 records exist outside this repository, supply them and re-open Z02. Otherwise accept that they are MISSING.
3. Decide whether to audit or ignore the branch `claude/hopeful-knuth-68qyvp`.
4. Use the L01 preregistered specs for L02–L04 unchanged; changing them would require a new spec version.
