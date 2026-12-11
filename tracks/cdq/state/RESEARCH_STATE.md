# CDQ — Research state (clean-room track)

Updated 2026-12-11 (Phase 1 code delivery). Taxonomy: verified identity / measured synthetic / untested hypothesis /
measured LLM result / negative / blocked. **No LLM experiment has been run yet. Nothing below is LLM evidence.**

## Verified (E01, local CPU, float64; `python run.py '{"node":"E01",...}'`, 58/58 checks)
- Prop. 1 covariance decomposition, Prop. 2 anchor/contrast + max identity, sufficient sign condition, Prop. 3 bound
  (empirical), graph quadratic form, PSD, nullspace = #components, componentwise λ₂ bound, γI+L PD, JᵀLJ = (BJ)ᵀΛ(BJ),
  finite-difference gradient of the full CDQ objective (rel. err < 1e-6), score gradient, logit-offset invariance,
  pack/unpack roundtrip and code legality at 2/3/4/8 bits, exact byte formula. Handoff toy_reference values reproduced exactly.
- Measured synthetic (NOT LLM evidence): exhaustive 2/3/4-bit 4-D lattice (10 seeds, λD=0.5): the edge objective chose
  the same codes as pointwise in 10/10 seeds at every bit-width (null result; shuffled-edge control differed at W2 only).
  Consistent with the handoff note that lattice leverage is weak (1/20 seeds).

## Implemented (Phase 1), not yet run on GPU
- Data engine (§05): F1–F4 programmatic worlds, checker-verified relevant/nuisance/paraphrase edits, A/B permutation,
  template-level split by SHA-256 rank (fit 4 / dev 2 / mech 2 / test 1 templates per family), test split locked.
- Quantizers (same packed format; labelled reimplementations): RTN, GPTQ-reimpl (non-true-sequential, no act-order,
  damp 1%), AWQ-reimpl (scale search + clip search, folded into RMSNorm/up_proj; o_proj skipped under GQA).
- Fair-GPTQ-style control (H + a·ΔXΔXᵀ, a = tr(H)/tr(D)), pairs-as-calibration GPTQ.
- Solver A (discrete ±1 code moves, empirical squared-gradient curvature proxy, actual-loss acceptance with K halving),
  Solver B-limited (fp16-stored softplus scales, AdamW), both; equal gradient-evaluation budgets.
- Metrics: DNR, R_cov, pair sign / contrast direction retention, correct-pair rate, nuisance violation + drift, margin
  RMSE, KL (top-64 + residual bucket), PPL; paired cluster bootstrap by world_id; Holm; margin-only flip predictor.

## Open risks / observations
- Smoke (tiny random model): Solver A rejected all proposals on the independent accept microbatch (Taylor sign verified
  correct; rejection = poor generalization of moves chosen on tiny data). Real-model acceptance rate is unknown; E02
  logs a 1-block profile on M0 before E05 runs. If acceptance ≈ 0 on M1, E05 FAILS honestly (no viable objective) —
  the plan allows one controlled E07 fallback.
- Teacher eligibility on these generators for 0.5B/1.5B models is unknown; < 30% in a family → E03 FAIL by preregistration
  (revise generator on fit/dev, re-register).
- CN (novelty audit) preliminary PASS for the scoped joint claim (coordinator note); Fair-GPTQ-style layerwise pair
  Hessian is NOT novel → built as a control in E06.
