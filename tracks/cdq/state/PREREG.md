# CDQ — Preregistered gate thresholds (Wave 1)

Registered 2026-12-11, BEFORE any LLM result exists for this track. Source: `handoff_v3.1/01_CDQ/plan.md` §08–§10
(Gate 1 engineering targets) and `job_graph.csv` release criteria. `gates.py` parses the JSON block below and never
loosens it. Any change requires a new `threshold_version`, a dated rationale below, and re-evaluation of affected nodes.
No threshold may be changed after seeing the result it governs.

## Operationalization (human-readable)
- Margin m = z_A − z_B at the answer position (single-token labels " A"/" B", validated per tokenizer + chat template).
- Primary subset = relevant edges whose teacher is correct at both endpoints with |m| ≥ 0.5 at both (teacher-only filter).
- DNR = sqrt(mean δ²)/max(sqrt(mean Dθ²),1e-8) on the primary subset. R_cov = E[δ²]/(E[e+²]+E[e−²]) = 1 − (normalized
  within-pair error covariance); R_cov differences between quantizers measure contrast damage *beyond* matched endpoint
  error scale (the identity is not itself evidence; the cross-cell spread is).
- All CIs: paired cluster bootstrap by world_id, 10,000 resamples, 95% percentile; edges paired by edge_id across arms.
- Splits: fit (solver only) / dev (selection) / mech (dedicated mechanism holdout, never used for selection) / test (final, locked; not generated in Wave 1).
- E01: every exact identity ≤ 1e-8 (float64); pack/legality checks exact; toy reproduction of the handoff values.
- E02: label-token validity ≥ 95% of nodes; teacher rescoring max |Δm| ≤ 1e-3; dequant-from-unpacked margins max |Δm| ≤ 1e-3
  vs fake-quant; code/scale/zero roundtrip exact and legal; no duplicate or split-crossing IDs; all loss terms finite.
- E03_Q (phenomenon): validity = teacher primary eligibility ≥ 30% in every family on dev and mech (else FAIL →
  revise generator on fit/dev and re-register), and ≥ 100 primary mech edges. PASS iff for at least one bit-width, some
  pair of quantizers has mech ΔR_cov with 95% CI excluding 0 and |ΔR_cov| ≥ 0.05, with the same sign on dev (point
  estimate). Matched-RMS random-perturbation null and the margin-only flip predictor Φ(−|m|/σ) are reported descriptively.
- E05 (objective screen, dev only): a CDQ arm is viable iff ΔDNR(arm − pointwise) has 95% CI upper bound < 0, pair sign
  retention drop ≤ 1 pp (point), and dev text KL ≤ 1.05 × pointwise. Selection: viable arm with the largest retention
  gain; ties (≤ 0.1 pp) → smaller λD. No viable arm → FAIL (E06/E07 blocked).
- E06 (pair specificity, mech holdout): true edges must beat EACH of shuffled, random-edit, endpoint-only (λD=0) and
  diag-matched (cross term removed; CN control) on DNR: estimate < 0 with Holm-adjusted two-sided bootstrap p < 0.05
  over the 4 comparisons, and retention not worse by > 1 pp vs each. Other CN controls are descriptive.
- E07 (solver choice, dev only): all arms legal + exact pack roundtrip; a solver variant at the selected λD is viable
  iff its dev objective (selected λD) is lower than the GPTQ init's. Selection = lowest dev objective; within 0.5% →
  prefer code-only (pure PTQ). No viable variant → FAIL.
- Gate nodes (CN, CG_Q, CG_L, CG_ALL): NEEDS_REVIEW with evidence summary. Gate-1 engineering targets for CG
  (from plan §10, used by E08/E09 in Phase 2): ≥ 10% relative DNR reduction vs matched pointwise on mech holdout;
  ≥ 2 pp paired retention improvement with positive 95% CI; same direction in both families; ≤ 2% relative PPL
  degradation; ≤ 1 pp generic dev macro drop; worst-family drop ≤ 5 pp; exact matched packed bytes.

```json
{
 "threshold_version": "CDQ-PREREG-v1.1-2026-12-11",
 "common": {
  "elig_margin": 0.5,
  "n_boot": 10000,
  "ci": 0.95,
  "min_family_eligibility": 0.3
 },
 "E01": {
  "identity_atol": 1e-08,
  "require_all_checks": true
 },
 "E02": {
  "min_label_valid_frac": 0.95,
  "max_teacher_rescore_diff": 0.001,
  "max_dequant_margin_diff": 0.001,
  "require_roundtrip": true,
  "require_unique_ids": true,
  "require_finite": true
 },
 "E03_Q": {
  "primary_split": "mech",
  "replication_split": "dev",
  "min_abs_delta_R": 0.05,
  "min_primary_edges": 100,
  "stat": "R_cov"
 },
 "E03_L": {
  "primary_split": "mech",
  "replication_split": "dev",
  "min_abs_delta_R": 0.05,
  "min_primary_edges": 100,
  "stat": "R_cov"
 },
 "E05": {
  "split": "dev",
  "dnr_ci_hi_lt": 0.0,
  "max_retention_drop_pp": 1.0,
  "max_kl_ratio": 1.05,
  "tie_retention_pp": 0.1
 },
 "E06": {
  "split": "mech",
  "gate_controls": [
   "shuffled",
   "random_edit",
   "endpoint_only",
   "diag_matched"
  ],
  "holm_alpha": 0.05,
  "max_retention_drop_pp": 1.0
 },
 "E07": {
  "split": "dev",
  "prefer_code_within_rel": 0.005
 },
 "CG": {
  "min_rel_dnr_reduction": 0.1,
  "min_retention_gain_pp": 2.0,
  "max_ppl_rel_degradation": 0.02,
  "max_dev_macro_drop_pp": 1.0,
  "max_worst_family_drop_pp": 5.0
 },
 "E04_Q": {
  "min_primary_edges": 100,
  "null_rms_ratio_range": [
   0.9,
   1.1
  ],
  "min_restored_blocks": 4
 },
 "E04_L": {
  "min_primary_edges": 100,
  "null_rms_ratio_range": [
   0.9,
   1.1
  ],
  "min_restored_blocks": 4
 },
 "E08_Q": {
  "split": "mech",
  "seeds": [
   17,
   29,
   43
  ],
  "pooled_dnr_ci_hi_lt": 0.0
 },
 "E08_L": {
  "split": "mech",
  "seeds": [
   17,
   29,
   43
  ],
  "pooled_dnr_ci_hi_lt": 0.0
 },
 "E09_Q": {
  "baselines": [
   "gptq_init",
   "pointwise"
  ],
  "max_ppl_rel_degradation": 0.02,
  "max_macro_drop_pp": 1.0,
  "max_worst_task_drop_pp": 5.0,
  "require_equal_bytes": true
 },
 "E09_L": {
  "baselines": [
   "gptq_init",
   "pointwise"
  ],
  "max_ppl_rel_degradation": 0.02,
  "max_macro_drop_pp": 1.0,
  "max_worst_task_drop_pp": 5.0,
  "require_equal_bytes": true
 },
 "E12": {
  "split": "dev",
  "release_dnr_ci_hi_lt": 0.0,
  "max_retention_drop_pp": 1.0,
  "bits": [
   2,
   4
  ]
 },
 "E14": {
  "split": "dev",
  "required_arms": [
   "pointwise",
   "combined",
   "anchor0",
   "margin01",
   "pointwise_margin01",
   "relevant_only",
   "nuisance_only"
  ]
 },
 "E15": {
  "split": "dev",
  "sizes": [
   256,
   512,
   1024,
   2048
  ]
 },
 "CG_ALL": {
  "pooled_split": "mech",
  "pooled_dnr_ci_hi_lt": 0.0,
  "pooled_retention_ci_lo_gt": 0.0
 }
}
```

## v1.1 additions (registered 2026-12-11, before any E04/E08/E09/E12/E14/E15 result; v1.0 thresholds unchanged)
- E04_Q/E04_L (diagnostic; PASS = valid measurement, result may be negative): GPTQ reference, pair-shuffled null,
  2 matched-RMS in-format random code nulls (achieved per-tensor RMS ratio median within [0.9, 1.1]), FP restoration
  of 4 blocks {0, L/3, 2L/3, L−1}; ≥ 100 primary mech edges; all metrics finite; codes legal.
- E08_Q/E08_L (mech holdout; selected solver + λD vs the SAME solver at λD=0, seeds 17/29/43; Qwen seed 17 reuses the
  E05 runs when the selected solver is code-only): PASS iff in every seed DNR(cdq) < DNR(pointwise) and pair sign
  retention(cdq) ≥ retention(pointwise), AND the seed-pooled paired cluster bootstrap ΔDNR has 95% CI upper bound < 0.
  The plan's targets (≥ 10% relative DNR reduction; ≥ 2 pp retention gain with CI lower bound > 0) are computed and
  enforced at CG_family.
- E09_Q/E09_L: finalist vs BOTH baselines (GPTQ init, same-solver pointwise): WikiText-2 VALIDATION PPL relative
  increase ≤ 2%, dev macro accuracy (ARC-E, ARC-C, HellaSwag, PIQA, WinoGrande validation, ≤ 500 items each, fixed
  hash subsample, zero-shot log-likelihood, length-normalized except WinoGrande partial scoring) drop ≤ 1 pp, worst
  task drop ≤ 5 pp, identical serialized quantized bytes and exact pack roundtrip. Point estimates decide; item-level
  bootstrap CIs logged.
- E12 (W2/W4 pilot, dev): PASS = both settings measured validly; per-setting release flag iff ΔDNR CI upper < 0 and
  retention drop ≤ 1 pp. E14 (factorial, dev): PASS = all 7 arms valid (diagnostic). E15 (calibration size, dev):
  PASS = all 4 sizes valid; curve reported.
- CG_family (NEEDS_REVIEW, proposed status): all prerequisites PASS AND E08 pooled targets (≥ 10% relative DNR
  reduction, ≥ 2 pp retention gain with 95% CI lower bound > 0) AND E09 criteria. CG_ALL: both CG proposed PASS and
  pooled (Q+L, E08 mech) ΔDNR CI upper < 0 and Δretention CI lower > 0.

## Change log
- v1.1 (2026-12-11): adds thresholds for E04/E08/E09/E12/E14/E15/CG_ALL (no existing threshold changed).
- v1.0 (2026-12-11): initial registration. E06 gate includes the diag-matched control requested by the CN audit
  (tightening only).
