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

## Implemented in Phase 2 (not yet run on GPU)
- E04_Q/L: GPTQ W3 reference; pair-shuffled null (re-pairing within family × edit type); two in-format matched-RMS
  random code nulls (RTN + random legal ±1 moves, per-tensor RMS matched; smoke ratio ≈ 1.00); FP restoration of
  blocks {0, L/3, 2L/3, L−1}; block_probe.csv rewritten after every intervention.
- E03_L (Llama-3.2-3B, shards W2/W3/W4); chat-template date pinned ("26 Jul 2024") so Llama prompts don't drift by day.
- E08_Q/L: selected solver + λD vs the same solver at λD=0, seeds 17/29/43; Qwen seed 17 reuses E05 when solver = code.
- E09_Q/L: GPTQ init / pointwise / finalist; WikiText-2 VALIDATION PPL (1024-token windows), ARC-E/C, HellaSwag,
  PIQA, WinoGrande validation (≤ 500 hash-selected items, zero-shot log-likelihood); exact bytes; per-item parquet.
- Gate aggregation CG_Q/CG_L (proposed status from prerequisite evidence + E08 targets + E09 criteria), CG_ALL
  (pooled Q+L E08 mech bootstrap). All return NEEDS_REVIEW.
- Wave-2 prep: E12_Q/L (W2/W4 pilot), E14_Q/L (7-arm factorial incl. relevant-only / nuisance-only), E15_Q/L
  (256/512/1024/2048 fit pairs). Thresholds registered in PREREG v1.1 before any result.
- Not coded: E10/E11 (no Qwen2.5-7B / Llama-3.1-8B asset), E13B/E13 (OmniQuant/EfficientQAT/QuIP#/AQLM/QDPO,
  Jacobian-matching control), E16 OOD generator, E17, E18/E19 (conditional), E20 kernel benchmark.

## Measured LLM results (negative, kept)
- E03_Q v1 (generator v1, Qwen2.5-1.5B-Instruct, W2/3/4 × RTN/GPTQ/AWQ): FAIL on preregistered validity — teacher
  eligibility < 0.30 (dev F3 0.048, F4 0.119; mech F2/F3/F4 also low); method-vs-method R_cov CIs on mech all straddle
  0 with n = 162 primary edges. Outputs marked STALE (old generator); retained as negative evidence.
- Response (PREREG v1.2, fit/dev evidence only): generator v2 for F2/F3/F4; local fit/dev screen eligibility
  fit .72/.95/.58/.89, dev .83/.95/.76/.82 (F1..F4); dev/mech enlarged to 1024/4000 pairs; E02 now gates on a
  fit/dev teacher screen.

## Open risks / observations
- Smoke (tiny random model): Solver A rejected all proposals on the independent accept microbatch (Taylor sign verified
  correct; rejection = poor generalization of moves chosen on tiny data). Real-model acceptance rate is unknown; E02
  logs a 1-block profile on M0 before E05 runs. If acceptance ≈ 0 on M1, E05 FAILS honestly (no viable objective) —
  the plan allows one controlled E07 fallback.
- Teacher eligibility on these generators for 0.5B/1.5B models is unknown; < 30% in a family → E03 FAIL by preregistration
  (revise generator on fit/dev, re-register).
- CN (novelty audit) preliminary PASS for the scoped joint claim (coordinator note); Fair-GPTQ-style layerwise pair
  Hessian is NOT novel → built as a control in E06.

## 2026-12-12 — E05-v1 FAIL → graph revision (PREREG v1.3, single pivot)
E05-v1 FAILED (no bug found; objective/metric mismatch). Graph revision: E05 node re-pointed to shards
cdq-e05v2-{pw,ld1,ld3,ld10} (unscaled δ² on DNR-primary relevant edges, λD ∈ {1,3,10}, same budget, same criteria,
dev only). E06/E07/E08/E09/E12/E14/E15/CG stay blocked on E05; they inherit `E05.objective=v13` if it PASSes.
E05-v1 shards/evidence retained as negative results. E05-v2 FAIL ⇒ method claim ends, path E.

## FINAL STATE 2026-12-13 (supersedes "no LLM experiment" statements above)
- PASS: E01, E02, CN, E03_Q, E03_L, E04_Q, E04_L, E05 (v2 pivot, λD=10: dev DNR .210 / retention .934 vs pointwise .392/.826), E06 (true .248 vs shuffled .308, endpoint .446, diag .330, random 1.0), E07 (solver = scale; DNR_dev code λ0 .376/λsel .210, scale λ0 .189/λsel .157, both λ0 .139/λsel .283), E12_Q/L, E14_Q/L, E15_Q/L.
- FAIL (genuine, audited): E08_Q ΔDNR −.0026 [−.0094, +.0038] (1.1% rel.), E08_L +.0026 [−.0002, +.0055] (−1.4%); target ≥ 10%. Retention +2.64 pp (Q) / +0.74 pp (L), CIs > 0.
- Key inference: solver capacity at λD=0 (E07) captures most of the gain; same-solver comparison (E08) leaves ≈ 0 for the δ² objective. λD=10 was selected with the code solver and applied to the scale solver (as PREREG prescribes) — a design weakness.
- Wave-2 diagnostics (Δ = CDQ − pointwise unless noted): E12 W2 Q +.282 / L +.063 (CDQ harmful at W2), W4 ≈ 0; E14 (Δ = arm − combined) Q: relevant_only −.015 (better), nuisance_only +.312; L: every arm better than combined; E15 Q n2048 +.334 (collapse), other sizes ≈ 0 to +.025.
- Method claim withdrawn → path E (atlas). CG_Q/CG_L/CG_ALL blocked. E09_Q/L run as descriptive cost check (owner 2026-12-13, `QTRI_FORCE CDQ/E09_*!`).
- Report: `../REPORT_NEGATIVE.md`; audit: `audit_E08.md`; full analysis: repo `HANDOFF_STATUS.md` §8.3.
- E09_Q (descriptive) FAIL: finalist PPL 24.12 vs pointwise 18.69 (+29%) vs GPTQ 26.81; macro .577 vs .599 vs .564. Pointwise scale solver alone: big gain over GPTQ at same bytes (side finding, novelty unchecked).
- E09_L (descriptive) FAIL: PPL GPTQ init 376.4 (anomalous — check GPTQ reimplementation on L), pointwise 16.12, finalist 21.65 (+34%); macro .453/.627/.622.
