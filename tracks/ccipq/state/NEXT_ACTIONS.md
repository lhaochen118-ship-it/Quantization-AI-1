# CCIPQ — next actions (2026-12-13)

Branch C is STOPPED before GPU: C-G2 = FAIL (preregistered calibration criterion; plan kill "estimator is
uncalibrated"). Per rules, no threshold change and no rescue without owner approval + new PREREG + fresh data.

1. Coordinator: review C-G0 (NEEDS_REVIEW, proposed PASS-NARROWED) and the PREREG v1.1 addendum (P↔X pairing bug fix,
   M instrument v1.1) — C-G1 r1 = PASS (`state/evidence/C0-02.json`); v1 FAIL preserved.
2. Do NOT launch `ccipq-c2-01` (code prepared and CPU-smoke-tested; jobs.py lists it with needs
   `C1-01.n_cal`, which gates.py only writes on C-G2 PASS).
3. Owner decision options (each needs a new PREREG + fresh held-out worlds 9100+):
   a. bias-corrected / debiased estimator (e.g. matched-capacity probes for FP and quantized features, or
      jackknife/two-sample-size extrapolation of CE), re-tested against the SAME C-G2 thresholds;
   b. replace interval calibration by a rank-only allocation claim (would be a weaker hypothesis — needs owner
      approval because the plan requires calibrated uncertainty);
   c. close Branch C as NO-GO and report the atlas (rank works, intervals do not; minimax beats pooled in disjoint
      regimes on exact losses).
4. Before any C2-01: AWQ reimplementation is -6.2% PPL vs official Qwen AWQ (outside the 5% validity band;
   GPTQ -4.7% inside). Re-check with C4 calibration or get an owner ruling, else the C-G3 AWQ arm is INVALID.
5. If C2-01 is ever approved: stage `qtri-asset-ccipq` (spec in `code/jobs.py: CCIPQ_ASSET_SPEC`), ~1.5 GPU-h.

## 2026-12-13 ~08:15Z — OWNER DECISION: BRANCH CLOSED (NO-GO)
- PREREG v1.1 addendum rejected → C-G1 = FAIL (v1). C-G2 = FAIL. All downstream nodes NOT_APPLICABLE.
- No further actions. See `../REPORT_NEGATIVE.md`, `audit_C1_01.md`.
