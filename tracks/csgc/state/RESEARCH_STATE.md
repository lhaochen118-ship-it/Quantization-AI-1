# CSGC-KV (Branch A) research state - candidate csgc-v1

| Gate | Node | Verdict | Evidence |
|---|---|---|---|
| A-G0 | A0_01 | PASS | evidence/A0_01.json, evidence/A0-01/* (K05_Q -14.8%, K05_L -17.1% FAIL confirmed; 0 unresolved conflicts; 0 doc overlap) |
| A-G1 | A0_02 | PASS: NARROWED-GO, obviousness risk HIGH, **ratification pending** | evidence/A0-02/NOVELTY_AUDIT.md, prereg_lock.json |
| A-G2 | A1_01 | PASS (CPU synthetic only) | evidence/A1_01.json, results/csgc-a1-01/out/ |

A1 key numbers (PREREG thresholds unchanged):
- G2.1 correctness all true; future-invariance max diff 0; pack parity 0.
- G2.2 oracle captured 0.961 (exact optimum in 80.3%).
- G2.3a csgc vs sc_separate pooled +7.40% (LCB +6.74%), 96 docs; G2.3b strata neg/zero/pos all Holm-rejected (+14.4/+10.4/+3.7%).
- G2.4 harmful-accept 0.063 (t09) / 0.020 (shift); G2.5 worst cell +0.21% (m4).
- Diagnostics: coupled_rtn is -121% vs static_calib (reproduces the AKV lesson); csgc_noval is 3.9% better than csgc but harmful 0.154.

Caveats: the synthetic generator was designed by this branch (static_calib beats rtn by ~62% here vs ~24% on real models), so A1 says nothing about real models. Disclosures: pre-freeze timing and characterization runs (seeds 999, 101, 1, 2, 1000, 1001; controls only); one gate dry run on partial data (nothing changed); two pre-outcome amendments (codec force_reject hook order; synth r>16 complement fix), both recorded in prereg_lock.json.
