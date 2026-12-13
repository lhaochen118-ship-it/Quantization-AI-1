# Audit — FQGQ B1-01 / gate B-G2 FAIL (coordinator, 2026-12-13)

Source: `state/evidence/B1-01.json` (fqgq-prereg-v1; 40 cells × 20 seeds; CPU, 5,845 s). There is no threshold or PREREG change after this FAIL.

## Verdict: genuine FAIL on two of the three sub-gates
- **G2a, prediction: FAIL.** The preregistered guard requires ≥50% of nonlinear cells to be certified local; 0/36 were (ratio 3.3–104 against a limit of 0.5). Only the 4 linear κ=0 cells were certified.
  - The ranking itself is fine: Spearman r32 is ≥0.92 on certified cells and ≥0.72 on all cells.
  - So the failure is the curvature certificate being far too conservative, not the metric G mis-ranking.
- **G2b, coverage: PASS.** Minimum coverage was 1.000 (threshold 0.95), but the bound is too loose to be useful.
- **G2c, discrete wins: FAIL (decisive).**
  - The lower confidence bound of the paired gain was above 0 in 0/14 predeclared win cells; 80% was required.
  - Mean paired relative gain was −0.719 and the median −0.55; +0.05 was required.
  - The YAQA-style Kronecker control (`kron_cd`) was the strongest control in 13/14 cells.
  - The candidate's own no-curvature ablation (r32_nocurv) beat the full candidate in 8/14 cells. So the curvature term, the only part not already covered by prior art, makes results worse.
  - Even the exact-G ablation beat `kron_cd` in only 4/14 cells. On this testbed the Kronecker metric is close to the ceiling of the whole approach.
- **Validity checks passed:** bytes are identical across arms (640 bits); the basis-invariance residual is ≤8.5e-11 with Kendall τ = 1; the exhaustive oracle ran.

## Process items (disclosed by the agent; no effect on the verdict)
- **First B-G1 gate run FAILED.** The spec checker matched a literal string. The checker code was fixed, not the PREREG or any threshold, and the failing record is kept as `B0-02_checker_bug_v0.json`.
  - This differs from CCIPQ v1.1, which changed the PREREG data construction. Even so, the owner should know a gate verdict changed after a code fix.
  - It does not matter here, because B-G2 fails regardless.
- **First B1 launch aborted** because of CPU thread oversubscription and was relaunched identically. The partial output is kept.
- **2-seed debug smoke run** was viewed after the freeze; no threshold changed.

## Consequences
- B-G3 and B2-01…B5-01 are pruned under the plan, using 0 GPU-h.
- Restarting Branch B would need a new hypothesis, a new PREREG and fresh seeds, and owner approval.
- Coordinator recommendation: close the branch. The novel component is the one that hurts, and the strongest control is prior art (YAQA-style).
