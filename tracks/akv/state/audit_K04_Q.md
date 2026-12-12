# Audit of K04_Q gate FAIL — 2026-12-12 (audit only; no code, threshold or PREREG change)

**Verdict: (b) genuine FAIL.** I found no measurement or gate bug.

## Checks
- **Config vs PREREG:** matches. M1, 2-bit, B=32, R=128, G=32, T=1024; 48 C4-dev + 16 synthetic docs (n=64); m ∈ {8,16,32}; ridge λ_rel ∈ {1e-3, 1e-2, 1e-1}; discrete arm = coupled, λ=0, 3 sweeps (plan §02 "λ=0 initially").
- **Measurement sanity:**
  - The K-only error is identical across arms (ek = 0.0410), so every arm shares the same quantized keys.
  - Decomposition identity rel err ≈ 2e-8.
  - RTN cross term ≈ 0, as expected.
  - Every refined arm has the same eval window (864 queries per doc).
- **Gate logic:** correct. A04 needs ridge(1e-2) ≥ 10% AND discrete ≥ 5% vs RTN, both with CI lo > 0.
  - Ridge 1e-2 passes at every m: +38% / +43% / +46%.
  - Discrete coupled fails at every m: −54% / −32% / −15%, i.e. **worse than RTN**.
  - No selection was written, which is correct.

## Mechanism of the failure (from the artifacts)
- **The solver overfits the anchors.** Coupled lowers the anchor objective 0.016 → 0.006 (m=16), but the held-out V error given K rises 0.022 → 0.064. The signed cross term does turn negative (−0.020), so part of the compensation transfers, but the added V error outweighs it.
- **Moves ≈ 6.5M per doc, about one per coordinate** (56 (layer, kv-head) × 28 blocks × 32 × 128). With λ=0 and an absolute acceptance tol of 1e-12, a move along any near-null direction is accepted.
- **The probe rows are nearly rank-deficient.** Effective rank is 2.8 / 3.3 / 4.0 for 32 tokens, and the median condition number is 7284 / 1303 / 576. Residual-window queries put almost no attention mass on a block 128 tokens back.
- **The same overfitting shows elsewhere:**
  - The OptR-style separate arm also hurts (−49% / −31% / −19%).
  - Ridge at λ=1e-3 hurts at m=8.
  - Ridge→nearest→polish hurts, because the polish has λ=0.
  - All of these improve as m grows.
- **Caveat on the ridge "capacity" bound.** It is centred on the original (unquantized) V. With large λ it approaches V itself, so part of its 38–49% gain is "no V quantization", not compensation capacity. This weakens what the A04 ridge half certifies. It is not a bug and does not change the FAIL.

## What follows per PREREG / plan / graph
- **No kill condition is triggered yet.** Plan §09 stops the main claim only on "no improvement across 2 families" or a novelty FAIL.
- **Blocked:** all Q-candidate descendants that need a K04_Q PASS: K05_Q, K06_Q, K07_Q, K09R_Q, K09T_Q, KG_Q, K10. Also blocked: K14_Q, K15_Q, K17_Q (they need a K04_Q PASS) and K13_Q/K12_Q (they need K05/K06).
- **Still DAG-eligible:**
  - K03_L, from the K02 PASS. The priority policy holds it until K06_Q and K08. Policy rule 4 allows a second-family diagnostic only for a family-specific failure, and this failure is general (solver overfitting).
  - K12B_Q/L, baseline-only, but blocked by missing assets.
- **Preregistered fallback:** plan §09 allows **one bounded solver rescue (K04/K05)**. The obvious candidate is already in the PREREG K05 arm list: the regularized discrete solver (coupled λ ∈ {0.01, 0.1}, normalized as in §02).
  - It needs a new immutable candidate version and a re-run of K04_Q with the rescue solver.
  - It must be decided by the coordinator before running. No thresholds change.
  - If it also fails A04, the Q main claim stops. Diagnostics and a negative report remain allowed.
