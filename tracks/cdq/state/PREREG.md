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
 "threshold_version": "CDQ-PREREG-v1.3-2026-12-12",
 "common": {
  "elig_margin": 0.5,
  "n_boot": 10000,
  "ci": 0.95,
  "min_family_eligibility": 0.3,
  "generator_version": "v2-2026-12-12"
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
  "require_finite": true,
  "screen_gate_model": "Qwen/Qwen2.5-1.5B-Instruct"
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

## v1.2 addendum (2026-12-12): generator revision after E03_Q eligibility FAIL. Registered BEFORE any re-run.
Trigger: E03_Q (generator v1) FAILED its preregistered validity rule (teacher primary eligibility < 0.30: dev F3 0.048,
F4 0.119; the gate also reported mech F2/F3/F4 values; mech values were NOT inspected or used for the revision beyond the
gate's FAIL line). Per this PREREG, the generator was revised using fit/dev evidence only:
- Evidence used: (a) per-template dev teacher accuracy from the E03 run's graph.jsonl (dev rows only); (b) a local CPU
  screen of the public Qwen2.5-1.5B-Instruct (bf16, same prompt/scoring code) on fit/dev splits; (c) a synthetic probe
  of F3 phrasings on items outside every split. Findings: F3 v1 teacher was at chance with a strong second-option bias
  (it ignored the numbers); yes/no forms, 'fewer', three-person and names-only forms were weakest; F4 v1 (aliasing
  bindings, step add/remove edits) near chance; F2 OR-rule template had fit eligibility 0.0.
- Changes (generator v2, `worlds.GENERATOR_VERSION`): F1 unchanged. F2: every rule has AND semantics; the p=2 phrasing
  is now a refusal rule ("refused if CLOSED or no badge"). F3: operands 1–25, every comparison decided by a gap ≥ 5,
  'more' questions only, options carry the counts (q0 "Name (N unit)", q1 "Name, with N unit", q2 numeric options).
  F4: box items have 3 steps (put c1, put c2, remove one), question "which ball remains", relevant edit = which ball is
  removed, nuisance = filler sentence; bindings = two variables + one overwrite + print, relevant edit = printed
  variable. Template ids, split assignment by hash, seeds, checker invariants and edge semantics are unchanged.
- Fit/dev screen of v2 (local CPU, Qwen2.5-1.5B-Instruct, primary relevant-edge eligibility): fit F1 .716, F2 .95,
  F3 .575, F4 .886; dev F1 .829, F2 .95, F3 .762, F4 .821 (n ≈ 80/160 relevant edges per family). Screening evidence
  only, not a gate result.
- Power: FULL sizes now dev = 1024 pairs, mech = 4000 pairs (were 512 / 2000; E03 v1 had only 162 primary mech edges).
  E03 thresholds unchanged (|ΔR_cov| ≥ 0.05, CI excludes 0, dev sign replication, ≥ 100 primary mech edges).
- E02 now also screens teacher eligibility on fit+dev (480 pairs each) for Qwen2.5-1.5B-Instruct (gating: every family
  ≥ 0.30 on both splits) and Llama-3.2-3B-Instruct (reported; E03_L keeps its own validity rule). Stricter only.
- No other threshold changed. All v1 E02/E03 outputs are STALE (old generator); they are kept as negative evidence.

## Change log
- v1.2 (2026-12-12): generator v2 (F2/F3/F4), dev 1024 / mech 4000 pairs, E02 fit/dev teacher screen gate.
- v1.1 (2026-12-11): adds thresholds for E04/E08/E09/E12/E14/E15/CG_ALL (no existing threshold changed).
- v1.0 (2026-12-11): initial registration. E06 gate includes the diag-matched control requested by the CN audit
  (tightening only).

## v1.3 addendum (2026-12-12): E05-v2 objective pivot — the ONLY pivot. Registered BEFORE any E05-v2 run.
Evidence: E05-v1 FAIL (code 78f46922b98d, results `cdq-e05-{pw,ld01,ld03,ld1}`, evidence `state/evidence/E05.json` kept
as a negative result). Dev ΔDNR vs pointwise: λD 0.1 +.144 [.114,.176], 0.3 +.076 [.049,.105], 1 +.019 [−.009,.048];
λD=1 retention +9.8 pp (CI>0). Bug audit: none (shared init codes, term reaches optimizer, dev diff term falls
monotonically .459→.263). Diagnosis: objective/metric mismatch — v1.2 minimizes ω-weighted Huber(δ/max(1,|Dθ|)) over
relevant+nuisance+paraphrase edges; DNR is the unscaled RMS of δ over primary relevant edges.
Change (objective only; owner-approved single evidence-based pivot):
- Differential term v13: L_diff = mean(δ²) with δ = e(x+) − e(x−), NO σ scaling, NO Huber, NO ω weights, edges =
  relevant edges whose fit-split endpoints are both teacher-correct with |m_θ| ≥ 0.5 (the DNR primary definition on fit).
  KL, anchor (λA = 0.25), λM = 0 unchanged.
- λD grid fixed now: {1, 3, 10}; pointwise (λD = 0) re-run under the same code. Jobs: cdq-e05v2-{pw,ld1,ld3,ld10}.
- Unchanged: Solver A and identical budget per arm (same P, passes, G, A, K rule, same GPTQ init codes), fit/dev splits,
  E05 viability criteria and selection rule (JSON block values identical), dev-only judgement; mech/test not inspected.
- Downstream (if PASS): arms with λD = "sel" inherit v13 (E06 diag-matched → unscaled cross-term-free 'sqdiag';
  dense control keeps its own edge set); selection adds `E05.objective = v13`.
- Stop rule: if E05-v2 FAILs, the CDQ method claim ends → path E (discovery-only atlas: E03/E04 diagnostics continue);
  no further objective, λ or edge-set changes will be registered.
