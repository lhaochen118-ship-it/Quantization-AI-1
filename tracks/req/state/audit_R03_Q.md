# Audit of the R03_Q gate FAIL (Qwen1.5-MoE-A2.7B, seeds 17/29/43) — 2026-12-12

Verdict: **no bug found; R03_Q is a genuine FAIL** under REQ-PREREG-v1. H1 is not met: pooled 0.0329, 95% CI
[0.0286, 0.0380], below the 0.05 threshold. Every other H1 check passes. No threshold, definition or PREREG text
was changed.

## Checks (tracks/req/results/req-r03-q-s{17,29,43}/out)
1. **Configuration.**
   - `cfg.quant=gptq` in all three shards, which equals the `R02_Q.quant` selection (dev NLL: GPTQ 2.613, RTN
     2.651, FP 2.500). Grid is W3, group 128.
   - The code sha differs per seed (1250f37f…, 2778154a…, f9b504fb…). This is expected, because GPTQ is
     calibrated on each seed's own calibration documents.
2. **Architecture.**
   - Inspection found 24 MoE layers, E=60, k=4, norm_topk_prob=false, and a gated shared expert.
   - R02_Q parity (which covers the shared-expert path): block relative error 4.2e-3 (limit 1e-2), route agreement 1.0.
   - The shared expert is subtracted as PREREG defines: routed target = teacher block(h) − shared(h_student).
3. **Protocol.** Setting is qprefix; layers are [0,5,9,14,18,23] (linspace over 24). Each layer/seed has 8,192
   stratified tokens covering all 128 holdout documents. Pool is m=min(60,4+4)=8, so N_1 = 1 + 4·4 = 17 sets.
4. **Oracle re-solve.** An independent SciPy SLSQP solve (multi-start, all 17 sets) on 40 random tokens of a
   seed-29 qprefix layer matches D_weight and D_swap to within 2.9e-6 of D_native. Recomputing D_native from the
   stored Gram matrices agrees to within 6e-6. KKT max is 2.4e-9 and there are 0 nesting violations.
5. **Gate arithmetic.** A hand recomputation (HT ratio per layer → mean over 6 layers → mean over seeds) gives
   per-seed 0.0404/0.0297/0.0285 and pooled 0.03288. This equals gates.py.
   - Seed-averaged qprefix exchange by layer: L0 1.2%, L5 6.3% (seed 17 alone 10.9%), L9 4.7%, L14 3.8%,
     L18 2.9%, L23 0.9%.

## Consequence
Together with R03_O (pooled 0.0295, CI [0.0287, 0.0304]; audit_R03_O.md), **H1 has failed on both pilot
families**. This meets the plan's kill criterion ("H1 fails on both pilots").
- REQ candidate work stops.
- No REQ node remains dispatchable:
  - Blocked by FAIL: R04_O/Q, R05_O/Q, R06_O/Q, R07_O/Q, R08_O/Q, R09_O/Q, R13_O/Q, R14_O/Q, R15_O/Q, R17_O/Q,
    R18_O/Q (needs R05), R19_O/Q (needs R07), RG_O/Q, R10, R11, R11M0/R11M, R12_O/Q, R16_O/Q, R17S_O/Q,
    R13S_O/Q, R20_O/Q, RALL, RFREEZE, R21 and R22.
  - R12B_O/Q (baseline prep) is scientifically ready but has no purpose once the candidate is stopped. It is not
    coded and must not be dispatched.
- The final test stays locked, because RFREEZE can never be reached.
- The only remaining work is the negative-only report (draft: tracks/req/REPORT_NEGATIVE.md). ORCHESTRATION §5
  permits it early on a stopped track. The reviewer records RG_O/RG_Q as closed on the R03 FAIL.
