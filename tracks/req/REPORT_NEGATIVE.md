# REQ — negative result report (DRAFT 2026-12-12)

Stopped at H1 (capacity gate) on both pilots. Thresholds REQ-PREREG-v1, fixed before any GPU run, unchanged. No learnability/causal/quality/deployment node (R05+) was run; nothing is claimed about them.

## 1. Question
Under W3 g128 routed-expert weight quantization (router and k unchanged), does single-expert exchange within the top-(k+4) pool beat native-expert weight re-optimisation? Metric: (D_weight − D_swap)/D_native at fixed native gain, quantized-prefix hidden states vs clean-prefix teacher. H1: ≥5% (mean of 6 layers), CI>0, all seeds>0, ≥4/6 layers CI>0, valid solver.

## 2. Setup
- OLMoE-1B-7B: 16 layers, E=64, k=8, W3 RTN (R02 dev pick).
- Qwen1.5-MoE-A2.7B: 24 layers, E=60, k=4, shared expert, W3 GPTQ-style reimplementation (R02 dev pick).
- Non-expert BF16; C4 doc-hash splits 256/128/128; seeds 17/29/43; 8,192 stratified tokens/layer with Horvitz–Thompson weights; exact fp64 simplex-QP oracle validated vs exhaustive search and SciPy. R02 parity ≈4e-3, 100% route agreement.

## 3. Results (seed means, quantized prefix)

| | OLMoE | Qwen1.5-MoE |
|---|---|---|
| H1 pooled | 2.95% CI [2.87, 3.04] | 3.29% CI [2.86, 3.80] |
| per seed | 3.03 / 2.95 / 2.86 | 4.04 / 2.97 / 2.85 |
| per layer | 0.1, 2.7, 5.0, 3.9, 3.3, 2.7 | 1.2, 6.3, 4.7, 3.8, 2.9, 0.9 |
| clean-prefix exchange | 0.1–0.4% | 0.6–1.5% |
| weight-only gain | 5.9–47% (clean ≈5%) | 5.2–15% |
| FP-route replay gain | 6.8–15% | 5.5–12% |
| tokens where oracle swaps | 44–51% | 22–47% |
| teacher experts in pool | ≥99% | ≥99% |

All other H1 checks passed; only effect size failed. An invalid GPTQ OLMoE run gave 3.2% → not quantizer-specific. Audits (no bug): `state/audit_R03_O.md`, `state/audit_R03_Q.md`.

## 4. Why it fails
- Membership flexibility is real but ≈3%; exhaustive search over the pool adds little.
- Weight error dominates: re-weighting recovers 2–15× more than swapping.
- Clean-prefix exchange gain ≤≈1%; it grows only under quantized-prefix drift, where replaying the teacher route already recovers more → mostly route-drift repair (OPERA-like), not new expert geometry.
- Oracle swaps often but gains little per swap → near-equivalent experts, not beneficial substitutions.

## 5. Implications
Kill criterion met; REQ stops before R05. Does not show distillation cannot help (untested). W2/W4 untested (bit-width switch excluded a priori). Any new variant needs a new preregistration and fresh data; no reuse of these results.

## 6. Salvageable descriptive findings (no novelty claim)
- Exact CI-backed decomposition of W3 quantized-block error on two MoE families: weight error dominates; membership ≈1% clean, ≈3% under quantized prefix.
- Large routing drift whose block-level cost is mostly recoverable by weights or FP-route replay — a negative control for routing-repair claims.
- Reusable tested tooling: exact simplex-QP oracle with KKT certificates, MoE adapter, RTN/GPTQ reimplementations with exact packing/byte accounting, HT sampling, document bootstrap, exact CPU-toy reproduction.

## 7. Artifacts
Evidence `state/evidence/{R01,R02_O,R02_Q,R03_O,R03_Q,R03N}.json`; audits `state/audit_R03_{O,Q}.md`; traces `results/req-r03-{o,q}-s*/out/trace_*.npz`; `state/PREREG.md`; code `tracks/req/code`.
