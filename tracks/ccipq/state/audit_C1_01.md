# Audit — CCIPQ C1-01 / gate C-G2 FAIL (coordinator, 2026-12-13)

Source: `state/evidence/C1-01.json` (threshold_version ccipq-prereg-v1, 36 held-out synthetic worlds, ts 07:28:42Z).
Rule: no threshold or PREREG change after this FAIL. Any follow-up is a NEW prereg with fresh held-out worlds, and the owner decides.

## Verdict: FAIL is genuine, not an infra or code artefact
- Checks passed: rank_n2048, seed_sets_disjoint, perm_null, unseen_template (ρ 0.923), distinguishable (margins 0.43 and 0.48 vs pooled), decision_vs_pooled (median W_p−W_c 0.192 on disjoint worlds), decision_vs_uniform, prereg_frozen.
- Checks failed:
  - coverage: 0.130 at n2048 with γ=0. All cells 0.099; n512 0.272. Threshold is ≥0.80.
  - false_safe under source shift: 0.085. Threshold is ≤0.05.

## Root-cause reading
1. **Systematic downward bias, not just narrow intervals.**
   - At n128 the mean D̂−D is −0.161 and D̂<D in 93% of cells.
   - At n2048 the agent reports underestimation in 98.6% of cells, by about 0.09 nats.
   - The median CI half-width is only 0.012, and the replicate SD at n512 is 0.016.
   - So the interval reflects sampling noise only. It misses the estimator's bias, consistent with the known finite-sample bias of plug-in information estimates.
   - Widening the intervals alone cannot fix this: a bias of about 0.09 against a half-width of about 0.012 is roughly 7×.
2. **Rank quality depends strongly on sample size.** The agent's headline did not mention this.

   | Pairs per stratum (n) | Median ρ | 90% CI | Min |
   |---|---|---|---|
   | 128 | 0.34 | [0.24, 0.47] | −0.07 |
   | 512 | 0.80 | [0.75, 0.84] | — |
   | 2048 | about 0.94 (rawD 0.951) | — | — |

   - The real-model calibration bar is ≥1024 pairs, and C0-02 projects ≥2475 pairs per stratum. The rank claim therefore holds only in the high-n regime.
   - Under source shift the median ρ is 0.626.
3. **False-safe rate also depends on n.** It is 0.163 at n128, 0.064 at n512 and 0.017 at n2048 in-distribution, but 0.085 under shift. The safety claim fails exactly in the shift case it is meant for.
4. **The allocation result survives.** Minimax-by-source beats pooled allocation on worst-source loss (median 0.192; c≤p in 75% of disjoint worlds). Without shift, though, the decision gain is 0 (median W_p−W_c = 0).

## Consequences
- C2-01 (GPU) stays held, with QTRI_HOLD including CCIPQ/C2_01.
- The method's core promise, "calibrated intervals," is not met. The kill condition "estimator uncalibrated" in the plan is triggered.
- The owner chooses one of three options:
  - (a) a new prereg for a bias-corrected estimator, under the same thresholds and with fresh worlds;
  - (b) a weaker rank-only claim, which changes the plan's requirement and needs explicit owner approval;
  - (c) closing Branch C as NO-GO.
- Coordinator recommendation: (c), or (a) at most once, with a cap.
  - Point 1 shows a structural problem: bias is 7× the half-width.
  - Point 2 already limits the rank claim to n ≥ 2048.

## Other process notes, for owner review
- **PREREG v1.1 addendum after the C-G1 v1 FAIL.**
  - What changed: a pairing-bug fix and a multi-hop item fix. Thresholds were unchanged, and v1 was kept in `results_superseded/`.
  - Why it is borderline: the standing rule says no PREREG change after a FAIL.
  - Mitigation: the v1 failure came from a data-construction bug, not from the outcome metric.
  - The owner must ratify or reject v1.1. If v1.1 is rejected, C-G1 stays FAIL.
- **AWQ W4 reproduction is outside the ±5% band.** Ours gives PPL 20.49 against the official 21.84 (−6.2%). It was calibrated on WikiText-2 train, the same domain as the test.
  - The AWQ arm is INVALID under the prereg rule until a C4-calibrated re-run.
  - GPTQ W4 is inside the band (−4.7%). Our GPTQ W3 PPL is 33.1, so CDQ's GPTQ result of 376 is specific to the CDQ reimplementation.
