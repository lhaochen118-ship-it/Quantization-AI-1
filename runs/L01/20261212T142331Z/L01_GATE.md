# L01 gate L0 — legacy evidence integrity: **PASS**

Job W1-07 L01. Its dependency, W0-01 Z00, passed G0. Thresholds follow V0.2. The preregistered spec is `legacy_reproduction_specs.md`, version L01-SPEC-1.0; its sha256 is recorded in `gate_evidence.json`.

| Criterion | Result | Evidence |
|---|---|---|
| TC-L01-01: CDQ — every reported number maps to raw evidence or is downgraded | PASS | All 13 quoted CDQ numbers match `toy_results.json`, which reproduces bitwise. I located the pair generation, loss, split and seeds (toy) in the ledger. The "lattice benefit" is **downgraded to INCONCLUSIVE**: it comes from 1 of 20 seeds, and the CI touches 0. No LLM CDQ number exists. |
| TC-L01-02: AKV — oracle and future-query results are labelled non-causal diagnostics | PASS | All 11 quoted AKV numbers match and reproduce bitwise. Every AKV toy result is labelled a **non-causal synthetic diagnostic**, and the anchor split is labelled an in-sample, oracle-like fit. Memory accounting is MISSING. No LLM AKV number exists. |
| TC-L01-03: REQ — the oracle upper bound and the learned-router result are kept separate | PASS | All 12 quoted REQ numbers match and reproduce bitwise. The ledger keeps separate rows: REQ-ORACLE-* is labelled ORACLE_ONLY_NOT_DEPLOYABLE (14.5–31.8%), and REQ-LEARNED-* is labelled NEGATIVE_TOY (0–0.21%; at most 0.66% of oracle gain). |
| TC-L01-04: one bounded experiment per legacy track, with no parameter grid | PASS | L02, L03 and L04 are specified with model, split, arms, metric, threshold, bootstrap CI, seeds, stopping rule and a runtime estimate (labelled as an estimate). Each hyperparameter has one value. |
| Gate: historical evidence is reproducible or clearly downgraded | PASS | All 3 of 3 toy artifacts reproduce bitwise (numpy 2.5.3), and 36 of 36 numeric claims match. Downgrades are recorded in `LEGACY_EVIDENCE_LEDGER.csv`. |

**Scope of the PASS.** The PASS covers **evidence integrity only**. None of the legacy methods has any LLM-level evidence.

**Release status of L02, L03 and L04.** They remain **not releasable** until Z03 (G2) and Z04 (G3) pass.
