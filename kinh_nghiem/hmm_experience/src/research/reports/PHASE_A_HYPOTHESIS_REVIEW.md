# PHASE A — Hypothesis review (30/11/2026)

*Deliverable 3 of Phase A. Status changes are backed by runs in the registry; criteria are the pre-registered ones of
`research/HYPOTHESES.md` (Master Plan v2.0 §5.3) unless stated.*

| H | Statement (short) | Evidence (30/11) | Status |
|---|---|---|---|
| **H2** | inverted-U gain vs single-image accuracy (quadratic coef < 0, peak 0.3–0.8) | 126 cells, 21 datasets: c = +0.19 [−0.64, +0.73]; gain decreases monotonically (ceiling) — F30 | **[S−] refuted** |
| H28 (new) | the inverted U is a ceiling artefact: normalised gain g = Δ/(1−x) is flat in x within a regime | pooled slope +0.009 [−0.23, +0.20]; regime means 0.90 / 0.46 / 0.30 / 0.24 / 0.08 — F30 | **[S+]** |
| **H5** | ρ̂ rises with frame rate; ≥ 0.3 at native rate on ≥ 3 datasets | nordseg 0.80 / 0.71 / 0.55 (stride 1/2/5), CMU 0.69 → 0.41 (q3); ≥ 0.3 on 5/5 — F31, run 20261130-515 | **[S+]** |
| **H6b** | β = 1/VIF(ρ̂, L_eff) within 0.1 of β* in ≥ 80 % | 4/8 — F31 | **[S−]** (as pre-registered) |
| H6a | asymptotic β∞ = (1−ρ)/(1+ρ) is optimal | within 0.06 of β* on 7/9 datasets (all but 4Seasons); 78 % < 80 % threshold — F31 | **[~] near-miss** (supports THEORY T1 on regular-speed data; reported as exploratory, the criterion is not met) |
| **H10** | oracle-emission swap removes more error than oracle-transition swap on ≥ 3/4 datasets | 4/4: 95/22, 99/83, 83/−3, 92/28 % — F32, runs 20261130-512/513/514/516 | **[S+]** |
| H11 (2nd clause) / H30 | same pose / R@1 with ≤ 50 % matching | VoI geometry at 33 % (RobotCar) and 11 % (CMU) of frames reaches 100 % / 93 % of the dense-geometry gain — F33 | **[S+] (H30)** |
| H12 / I30 | geometric evidence propagates through the HMM | fair protocol: CMU +0.153, RobotCar +0.045 over single+geo; non-geometry frames 0.886 vs 0.820 — F33 | [S+] (2 datasets; 4Seasons in progress) |
| H29 (new) | sparse geometry 1/k (k ≤ 5) keeps ≥ 70 % of dense gain | 76 % (k=2), 62 % (k=3), 49 % (k=5) — F33 | partial |
| H31 (new) | conditional / clipped geometric LLR halves CW after wrong geometry | −25…28 % RobotCar, ≈ 0 CMU — F33 | **[S−]** |
| H13 | held-out dataset keeps ≥ 50 % gain | 4/4 cells (E21); extension in E38 confirmation set (E49) | [S+] (2 datasets) |
| H9 | hubness correction reduces lock-in ≥ 30 % | not run (E51, low priority after F32: emission structure matters, hubness is one candidate) | [H] |
| H19 | recovery / multi-mode reduce false-lock duration | not run (E50, Phase C/D) | [H] |
| H24–H26 | selector v2 / BMA-in-HMM / stacking | wave W1 (E38) | running |
| H27 | regime descriptors predict the chosen family | after W1 | [H] |
| H34 | conclusions replicate on never-seen data | W1 confirmation set (E49) | running |

## Experiments still to run (specs in plan v1.1 §6)
E47 sub-node position resolution (H32), E48 map-density invariance (H33), E50 off-map v2 (H19), E51 hubness (H9);
k09 on Oxford / MSLS once an image dataset with matching names is available (W2 covered 4Seasons).
