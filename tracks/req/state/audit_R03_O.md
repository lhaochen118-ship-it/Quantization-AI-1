# Audit of the R03_O gate FAIL (RTN re-run, seeds 17/29/43) — 2026-12-12

Verdict: **no bug found; R03_O is a genuine FAIL** under REQ-PREREG-v1 (H1 not met: aggregate 0.0295 < 0.05).
No threshold, definition or PREREG text was changed.

## Checks performed on the artifacts (tracks/req/results/req-r03-o-s{17,29,43}/out)
1. **Quantizer configuration.** `quant.json` gives method rtn, 3 bits, group 128, compression 3.97x. The code
   sha256 is c36222d0846c… and is identical for all three seeds, as expected because RTN does not depend on data.
   The `cfg.quant=rtn` setting comes from R02_O's dev-NLL selection: RTN 2.822 vs GPTQ-style 2.917, FP 2.645.
2. **Architecture.** The adapter found 16 MoE layers, E=64, k=8 and norm_topk_prob=false (native gain is not
   forced to 1). Layout is fused and there is no shared expert. R02_O parity: block relative error 4.1e-3 (limit
   1e-2) and route agreement 1.0.
3. **Protocol matches PREREG.** Setting is qprefix, layers are [0,3,6,9,12,15], and each layer/seed has 8,192
   stratified tokens covering all 128 holdout documents. The pool is m=min(E,k+4)=12, with N_1 = 1 + 8·4 = 33
   sets. The fixed-gain simplex is used.
4. **Oracle solver.** An independent SciPy SLSQP solve (multi-start, every N_1 set) on 30 random tokens of s43
   L9 qprefix matches the stored D_swap to within 1.1e-6 of D_native. The float32-stored Gram matrices explain
   the residual. The phase-1 audit gave the same agreement on the GPTQ traces for D_weight and D_swap. The R03
   KKT max is 9e-10 and there are 0 nesting violations.
5. **Gate statistic.** A hand recomputation (Horvitz-Thompson ratio per layer, mean over the 6 layers, mean over
   seeds) gives per-seed 0.0303/0.0295/0.0286 and pooled 0.02947. This equals gates.py.
   - Per-layer values for s17 are L0 0.001, L3 0.032, L6 0.053, L9 0.036, L12 0.033, L15 0.027.
   - Only L6 reaches 5%, and only in some seeds.
6. **Consistency.** The earlier GPTQ-coded run gave 0.032, so the result does not depend on the quantizer.
   Exhaustive search over every subset of the 12-expert pool adds nothing material (seen on the GPTQ traces),
   so the null is not an artefact of restricting to one swap.

## What follows (PREREG v1 + V3.1 handoff DAG; nothing loosened)
- **R03_O FAIL is a measured scientific failure.**
  - Its O descendants are blocked: R04_O, R05_O, R06_O, R07_O, R08_O, R09_O and RG_O.
  - The O Wave-2 nodes are also blocked: R13_O, R14_O, R15_O, R17_O, R11, R12_O, R16_O, R17S_O and R20_O.
  - No pre-registered rescue applies. R18 needs an R05 FAIL with capacity present, and R19 needs an R07 load
    failure.
  - Switching bit-width is excluded (W3-headroom risk was registered).
  - Backup A (discovery-only) needs capacity to pass H1, so it does not apply either.
- **The plan's kill criterion is "H1 fails on both pilots".** REQ is therefore not yet killed.
  - R03_Q's only scientific prerequisite is R02_Q, which has PASSED. R03_Q (3 seeds) should therefore run as
    the second-family H1 test.
  - It uses the identical v1 thresholds and the `R02_Q.quant` selection from R02_Q's gate.
  - If R03_Q also FAILs, REQ stops and only a negative report is written.
  - If R03_Q PASSes, the Q lane continues (R04_Q → R05_Q → R06_Q …). Any H1/H5 claim must then be scoped to the
    Q family, because "both families" can no longer hold.
- **Dispatchable Wave-2 REQ nodes now:**
  - None of the coded ones. R13, R14 and R15 need R03+R04 or R05+R06 PASS for their family.
  - R12B_O/Q (baseline prep, needs only R02) is scientifically ready, but it is not coded. The priority policy
    also holds full baseline GPU prep until the family proof, so it stays held.
  - R14_Q and R17_Q open only after R03_Q and R04_Q PASS.
- **Optional (needs explicit reviewer approval).**
  - A descriptive R04_O run on the existing traces (CPU, about 0.2 h) could explain the null: margin and
    geometry correlates.
  - The DAG blocks it on R03_O FAIL. It would be a reviewed negative diagnostic, not a gate input.
