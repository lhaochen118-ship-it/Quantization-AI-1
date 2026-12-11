# PROTOCOL (v1, locked 2026-11-27 before any HMM test-set result was inspected for method selection)

## Inputs allowed at query time
One monocular camera stream (query descriptors, timestamps/order). Map: reference images, their descriptors and
their poses (for graph construction). **No** query GT pose, GPS, IMU, LiDAR, second camera. Oracle variants
(GT motion, GT condition, GT emission) are diagnostics only and are labelled `oracle`.

## Datasets / episodes (feature bank = Kaggle dumps nb15a–d, k01; fp16 L2-normalised descriptors)
| Episode | Map | Queries | Positives (GT) | Sequences | Calibration split |
|---|---|---|---|---|---|
| Nordland (`nord`) | summer, 4500 frames uniformly sub-sampled from 35,768 common frames (stride≈7.9) | spring, fall, winter (same 4500 frame ids) | |Δidx|≤1 sampled frame (≈±8 raw frames) | each season cut in 10 route blocks of 450 frames (30 sequences) | blocks b with b mod 3 = 0 (12 seq.) |
| Nordland video-rate (`nordseg`) | summer, 2 contiguous blocks × 2500 frames (common idx 10000–12499, 25000–27499) | spring/fall/winter | |Δraw frame|≤10 | sub-sequences of 500 frames | sub-seq id mod 3 = 0 |
| RobotCar Seasons v2 (`rc`) | overcast-reference rear, 6954 imgs, ordered by timestamp, NVM poses | 1906 rear train queries (9 conditions) | ‖ΔC‖≤5 m and Δθ≤30° | split at condition change or gap>2 s (225 seq.) | seq id mod 3 = 0 |
| Extended CMU Seasons (`cmu`) | per slice (6,7,8,10,11,12,13,21,22,23,24) database c0 | dated query c0 with GT | ‖ΔC‖≤5 m and Δθ≤30° | (slice, date), split at gap>2 s | (date index + slice) mod 3 = 0 |

Frames with no positive are excluded from R@1/NLL (reported as `n`); they are used only for off-map analyses.

## Selection rule
Every tunable (τ, LLR weights, kernel mean/std, β, velocity bins, IA (β₀,κ), SeqSLAM L/enhancement,
keyframe threshold) is selected on calibration sequences by event NLL (SeqSLAM: by R@1, since it has no
probabilistic output). Test sequences are evaluated once per (method, config).

## Metrics
R@1 (top-1 on-map node in positive set), event NLL = −log Σ_{j∈pos} b(j) (clip 1e-6; null mass counts as
error), confidence q = posterior mass within the map-only tolerance neighbourhood of the prediction,
ECE (15 bins), Brier, CW@0.9 = P(q>0.9 ∧ wrong), AUROC(q→correct), AURC. CIs: bootstrap over whole test
sequences (1000 resamples); paired differences use the same resampled sequences.

## Causal modes
`online` = filtering (o_{1:t}); `fixed-lag ℓ` = o_{1:t+ℓ} (reported separately with latency ℓ frames).

---
# PROTOCOL v2 — model selector v2 (locked 2026-11-30 before wave W1; DECISIONS D18; code `hmmloc/exp/e38_selector.py`, `hmmloc/select.py`)

Inherits v1 (inputs, datasets, splits, metrics, causal modes). Adds:

**Families** (all hyper-parameters chosen on calibration sequences only): M0 calibrated single image (= degenerate HMM,
leak 1); fixed kernel; LV; LV+ME; LV+ME+IA (conditional on the LV+ME choice of the same fold); IMM+ME (mixing to the
calibration speed prior, stay ∈ {0, 0.9}, γ ∈ {0, .25, .5}; nests the fixed velocity mixture at stay = γ = 0); IMMB =
IMM+ME + one broad fixed-kernel mode N(median calib speed, median calib speed), prior weight 0.3 ("BMA inside the HMM").
Grids = v1 grids extended where the v1 selector hit the edge (A46): β adds 0.1, vstd adds 1.5. Leak ∈ {1e-3, .03, .1, .3}
is a second-stage hyper-parameter of every family, chosen inside the folds.

**Selectors.** S1 = v1 rule replicated exactly (reference). S2 = cross-fitted family choice (K = 5 folds of calibration
units; unit = calibration sequence, or contiguous chunk when < 10 sequences) + paired one-SE rule toward the simpler
family (order M0, fixed, LV, IMM, LV+ME, IA, IMMB). **S3 (PRIMARY)** = S2 restricted to families whose out-of-fold R@1 ≥
out-of-fold R@1 of the fixed kernel − 0.005. S4 = stacking (linear pool, weights maximising the out-of-fold event log
score). Test is evaluated once per family refit and per selector; nothing on test is used for any choice.

**Success criteria (plan v1.1 §3 B6), decided before W1:**
1. non-inferiority of S3 vs single image: lower 95 % bound of ΔR@1 > −0.005 on ≥ 95 % of cells with ≥ 10 test units, and
   no cell with point estimate < −0.005;
2. losses vs causal SeqSLAM (CI-based) ≤ those of S1 under the same rule;
3. per dataset: NLL(S3) ≤ 1.02 × NLL(S1) and CW@0.9(S3) ≤ CW@0.9(S1) + 0.005;
4. family choice predictable from label-free calibration descriptors (leave-one-dataset-out accuracy ≥ 70 % and above
   the majority baseline);
5. selection stability: modal family share ≥ 0.7 in ≥ 80 % of cells (bootstrap of calibration units).
Primary contrast (Holm family F4): dataset-level ΔR@1 and ΔNLL of S3 vs S1.

**Confirmation set (E49), never evaluated before 30/11, run once in W1:** Oxford traversals `TRAV_QUERIES_ALT["oxford"]`
(rule: unused traversals sorted, every 5th, 7 of them) × {NetVLAD, CosPlace, SALAD, MegaLoc}; Boreas query traversals
8–15 × {NetVLAD, DINOv2}; Nordland time-warp seeds 4, 5 and nordseg1 time-warp seed 2 × {NetVLAD, SALAD}; CMU every
2nd query × {NetVLAD, SALAD}. Reported separately from the development cells.

**Exclusions:** saturated cells (single-image test R@1 ≥ 0.99 in the current E18 run, the rule of every existing table):
boreas:8 SALAD/MegaLoc, St Lucia CosPlace/SALAD/MegaLoc.

**Statistics (plan v1.1 A3):** every run stores per-50-frame block statistics (`blockstats.npz`); cluster bootstrap with
the minimum-unit rule; non-inferiority by one-sided bounds; dataset-level aggregation.

# PROTOCOL v3 — dependence-aware emissions + selector v3 (locked 2026-12-01 before wave W3; DECISIONS D21; code `hmmloc/exp/e52_v3.py`)

*Erratum (30/11, written during W3, no rule changed): the lock date is 2026-11-30 13:18 UTC (commit 1c85ce2, pushed before
the first W3 kernel); "2026-12-01" and "01/12" below are a typing error. Analysis note: the sentence "the 14 E49 cells are
reported with the development cells" admits two readings of "development cells" in the dev clauses; `stats_e52.py` therefore
evaluates every dev clause on dev (126) and on dev + E49 and calls a verdict unambiguous only when both agree.*

Inherits v2 (families, grids, units, folds, statistics, exclusions). One experiment, **E52**, re-runs EVERY E38 cell
(126 development + 14 E49 cells, now "seen") on one code version and adds the confirmation set v2 below.

**New families** (fixed transition kernel, all hyper-parameters on calibration; grids fixed here):
- **AR** (H36): AR(1)-conditional emission l~_t = [l_t − ρ (sd_t/sd_{t−1}) A^T-carried l_{t−1}] / (1+ρ)
  (`emission.ar_whiten_`), ρ ∈ {0.25, 0.5, 0.75}, β ∈ {0.2, 0.35, 0.5, 0.75, 1.0, 1.5}, kernel grid as fixed.
- **HUB** (H37 = H9): similarity s − λ·h_j, h_j = map-only hubness (mean top-10 similarity of map node j to
  non-neighbouring map nodes) standardised to zero mean / unit sd and multiplied by the median per-frame sd of the
  calibration similarity rows (so λ is in units of the score spread), temperature refitted on calibration,
  λ ∈ {0.25, 0.5, 1.0}, β as fixed. *(Amended 01/12 before any W3 run, after the independent review found the raw
  hubness offset as large as the matching signal; no result had been produced.)*

**Selectors.** E38 rules recomputed as replicas (S1, S2, S3, S4). New:
- S2v3 / S3v3: same grouped folds; the one-SE standard error is taken over the protocol units (sequence, or contiguous
  chunk when < 10 calibration sequences) — fix of A55. Order M0, fixed, HUB, AR, LV, IMM, LV+ME, IA, IMMB.
- S4v3: stacking of all 9 families.
- **H35 (PRIMARY of v3)** = M0 if S3v3 picks M0, else S4v3.

**Hypotheses and decision rules (decided before W3):**
- **H35** (primary). On the confirmation set v2: H35 non-inferior to the single image (one-sided 95 % lower bound of ΔR@1
  > −0.005) on every non-saturated cell with ≥ 10 test units and point estimate ≥ −0.005 on every cell; AND, on the
  development cells, dataset-level DL pooled ΔNLL(H35 − S1) < 0 with CI excluding 0 and ΔR@1(H35 − S1) lower bound
  > −0.002. Support needs both.
- **H36** (AR emission). Development cells, family refits: DL pooled ΔNLL(AR − fixed) < 0 with CI excluding 0 AND pooled
  ΔR@1(AR − fixed) lower bound > −0.005. Secondary (descriptive): larger gain on datasets with higher ρ̂ (E42).
- **H37** (hubness). Same rule for HUB − fixed.
- **H38** (stacking with the new families helps). DL pooled ΔNLL(S4v3 − S4_e38) < 0 with CI excluding 0.
- Replication checks (not hypotheses): S1 on current code equals E38 W1 S1 on every post-review cell (ea972ab, 51 cells:
  identical R@1); E38 replica S3 equals the post-hoc reselection (E38_RESELECT.json) on every cell.

**Confirmation set v2 (never evaluated before 01/12; run once in W3):**
`oxford:alt2` (`TRAV_QUERIES_ALT2`: traversals used by neither E18 nor E49, sorted, every 4th, 7) × {NetVLAD, CosPlace,
SALAD, MegaLoc}; `boreas:16-24` (query traversals 16–23) × {NetVLAD, DINOv2, CosPlace}; Nordland time-warp seeds 6, 7 ×
{NetVLAD, SALAD}; nordseg1 time-warp seed 3 × {NetVLAD, SALAD}. Saturated cells (single R@1 ≥ 0.99) are excluded by the
v2 rule. The 14 E49 cells are reported with the development cells (they motivated H35).

**Geometry (W4, E44 v2):** k09 for oxford / rc / cmu / 4s ×3, NetVLAD and SALAD, candidates = top-10 single ∪ top-10
appearance-HMM (`research/k09v3/make_pairs3.py`); arms S5 / H5 / U as E44 (U = top-5 ∪ top-5). Rules of E44/E45/E46
unchanged. Question (task 3): does the VoI result (≈1/3 of matcher calls ≥ 90 % of the dense gain) hold with SALAD and on
Oxford? Criterion: VoI@0.33 ≥ 0.9 × dense gain on ≥ 2/3 of (dataset, descriptor) cells.

# PROTOCOL v4 — E53: edge evidence, multi-descriptor emission, fixed-lag / adaptive commitment, conformal sets
*(written 01/12/2026; LOCKED 01/12 13:45 UTC by the commit 'PROTOCOL v4 LOCKED' that precedes the first W6a kernel; code `hmmloc/exp/e53_v4.py`, `hmmloc/{smooth,edge,fuse,conformal}.py`;
plan `ke_hoach/KE_HOACH_TRIEN_KHAI_W6_W9.md` §2–3; decisions D25–D27)*

Inherits v3 (inputs, datasets, splits, metrics, families, grids, units, grouped folds, statistics, saturation exclusions).

**Cells.** W6a: every E52 cell (153 = dev 126 + E49 14 + confirmation v2 13) as single-descriptor cells, plus U1 cells =
every (dataset, seed) with >= 3 standard descriptors {netvlad, cosplace, mixvpr, salad, megaloc, dinov2} among its E52
cells (20). W6b (confirmation set v3, never evaluated before, run once after the dev verdicts): `oxford:alt3`
(`data.TRAV_QUERIES_ALT3`: traversals used by none of E18/E49/E52, sorted, every 3rd, 7) × {netvlad, cosplace, salad,
megaloc} + U1; `boreas:24-28` (query traversals 24–27 in E18 order; 28–29 stay unused) × {netvlad, dinov2, cosplace} + U1; `nord-tw` seeds 8, 9 × {netvlad, salad, cosplace,
megaloc} + U1; `nordseg1-tw` seed 4 × {netvlad, salad}; `nusc:bos,sg-one` (nuScenes CAM_FRONT key frames, map = first
ceil(n/2) logs of the area by date, queries = the others, one sequence per scene, positives <= 25 m and <= 30°, spatial
graph, calibration = every 3rd query scene; areas sg-queen / sg-holl dropped BEFORE any run because only 11 / 3 test scenes
have a positive) × 6 standard descriptors + U1.

**Reuse of E52 (single-descriptor cells of W6a).** The 9 E52 families' fold / refit configurations, S3v3 and W3 are
read from `hmmloc/exp/e53_e52sel.json` (generated by `research/e53/make_e52sel.py` from the E52 metrics); every
data-derived constant is recomputed and asserted equal; out-of-fold statistics are recomputed by running the stored fold
configurations. R0 (replication): test R@1 identical for single, H35 and every family, NLL relative difference <= 1e-5,
S3v3 identical, recomputed W3 within 1e-4 of E52 (tolerances set from measured cross-machine drift of float32 BLAS / SIMD
exp, review 01/12: NLL up to 1.6e-6, W3 up to 2.8e-5 on identical code; the H35 replica uses the stored W3 itself). Cells without an E52 run use the E52 selection code on the full grids.

**New family V1** (single-descriptor cells): fixed kernel with edge evidence lambda_t(i,j) = exp(gamma g_t(i,j)),
g_t(i,j) = cos(q_t − q_{t−1}, r_j − r_i) (`hmmloc/edge.py`; leak jumps get Lambda_t(i) = sum_j A(i,j) lambda_t(i,j));
gamma ∈ {0, 0.5, 1, 2, 4, 8} × beta ∈ {0.1, 0.2, 0.35, 0.5, 0.75, 1.0} on the (mean, std) of the fixed family's choice
in the same fold (refit: its refit choice); cross-fitted like IA; second-stage leak ∈ {1e-3, 0.03, 0.1, 0.3}.
**H35v4** = M0 if S3v4 (guarded one-SE choice, order M0, fixed, HUB, AR, V1, LV, IMM, LVME, IA, IMMB) picks M0, else
S4v4 (stacking of those 10 families). U1 cells: the 9 E52 families on the fused episode; "H35v4" there = H35 on U1.

**U1** (`hmmloc/fuse.py`): weights of the per-frame z-scored similarities fitted by conditional logit of the positive
set on the candidate set (union of each descriptor's top-100 by z, plus the positives) over all calibration frames with
a positive (start c* 1, c* = bounded 1-D minimiser on [1e-3, 50]; L-BFGS, analytic gradient; signed weights); fused
similarity 0.05 sum_k w_k z_k; temperature refitted on full rows (asserted inside the grid); appearance change and map
hubness from the equal-weight concatenation of the L2-normalised descriptors.

**T1** (`hmmloc/smooth.py`): exact fixed-lag posteriors p(x_t | o_{1:min(t+l, sequence end)}) of every family of the
final pool (same model as the filter incl. leak, velocity mixing, velocity emission, beta schedule, edge factors),
pooled with the H35v4 weights, l ∈ {0, 1, 2, 3, 5, 10}. **T2**: commit at the smallest l with local confidence (mass
in the tolerance neighbourhood of the prediction) >= theta, else at l = 10; theta* ∈ {0.5, 0.6, 0.7, 0.8, 0.9, 0.95,
0.99} maximises, on calibration (refit configurations, H35v4 weights), the adaptive R@1 minus the fixed-lag curve
interpolated linearly at the adaptive mean (effective) delay; first maximum in grid order.

**S** (`hmmloc/conformal.py`): APS score s_t = sum_i p_t(i) 1[p_t(i) >= p_t(j*)], j* = best positive; set C_t(q) =
{j : cum_t(j) <= q} ∪ {MAP}; q_hat = ceil((n+1)(1−alpha))-th smallest calibration score; calibration scores of H35v4 are
out-of-fold (fold configurations, stacking weights refitted without the fold: CV+); single image: tau on calibration;
alpha ∈ {0.05, 0.1 (primary), 0.2}. Out-of-fold is at FRAME level (a calibration frame's score comes from the
configurations / weights of its unit's fold). This is cross-fitted split-conformal (not Barber et al.'s CV+ bound): the
fold weights reuse out-of-fold masses whose configurations saw fold fo (second order), and U1 weights / tau are fitted on
all calibration data; coverage is therefore checked empirically on test and on the confirmation set (H43, H44). S3: commit iff |C_t(q_hat(0.1))| <= k*, k* = the largest k ∈ {1, 2, 3, 4, 5, 7, 10,
15, 20, 30, 50, 100, 200, 500, 1000} whose calibration far-error rate among committed frames is <= 0.02 (0 = abstain).
Far error = wrong and not a near miss (near miss: the prediction's tolerance neighbourhood contains a positive).

**Decision rules** (dataset level; DL pooling with SE floor 1e-3; cluster bootstrap over test sequences, 50-frame blocks
when < 10; saturated cells excluded; `research/audit/stats_e53.py`):
- R0 must hold on every reuse cell before any v4 result is reported.
- **H39** (V1): dev G1 datasets pooled ΔR@1(F:V1 − F:fixed) >= +0.01 with CI lower bound > 0, AND the other regimes'
  pooled CI lower bound > −0.005.
- **H40** (U1): dev U1 datasets pooled ΔR@1(H35-U1 − H35 of the best descriptor) >= +0.01 with CI lower bound > 0 and no
  dataset point estimate < −0.005; best descriptor = smallest calibration out-of-fold event NLL of its H35 pool.
- **H41** (T1): ΔR@1(H35v4 lag 2 − H35v4) >= +0.02 on >= 2/3 of the dev datasets.
- **H42** (T2): adaptive advantage at theta* > 0 on >= 2/3 of the dev datasets and pooled CI lower bound > 0.
- **H43** (S1): at alpha 0.1, median |C| of H35v4 <= 1/5 of the single image's on >= 2/3 of the dev datasets AND test
  coverage >= 0.88 on >= 2/3 of them (dataset value = median over its cells of the per-cell ratio of median set sizes;
  coverage = mean over its cells).
- **H44** (S2): coverage >= 0.85 at alpha 0.1 on every dataset of the confirmation set v3.
- **H45** (S3): far-error rate among committed frames <= 0.02 with commit rate >= 0.80 on >= 2/3 of the dev datasets.
- Datasets are the `dataset` bases (time-warp variants nord-tw / nordseg1-tw and query subsets cmu-q* are their own
  datasets, as in v2/v3). theta* (T2) uses in-sample refit posteriors on calibration; q_hat uses out-of-fold ones.
- **C3** (confirmation v3): H35v4 non-inferior to the single image (one-sided 95 % lower bound of ΔR@1 > −0.005) on every
  non-saturated cell with >= 10 test units and point estimate >= −0.005 on every cell.

*Erratum v4 (01/12 14:50 UTC, during W6a, no rule changed): the reuse-mode structural assertion on the HUB temperatures
compared floats for exact equality; `np.logspace` grid values can differ by 1 ulp between CPUs (boreas:8 DINOv2 on an AMD
L4x4 VM failed the assertion with the SAME grid point selected). The assertion now uses a relative tolerance of 1e-12; the
cell is re-run with this commit; the other 172 W6a cells are unaffected (their assertion held).*

### PROTOCOL v4 addendum A1 — H46 gated U1 (locked 01/12 ~16:00 UTC, BEFORE any W6b / confirmation-v3 result was read)

*Status at lock: W6b (confirmation set v3) kernels had finished on Kaggle except one session; their rows exist only in the
wave worktree registry, which nobody had read; the main registry held 0 confirmation-v3 rows. The dev analysis that
motivated H46 is exploratory (post hoc on dev, reported as such).*

- **Rule G (gated U1):** for a U1 cell (dataset, seed) with descriptor set D, let d* = argmin over d in D of the calibration
  out-of-fold event NLL of H35 (`sel.oof_nll_H35`, the H40 reference). Use the U1 cell's H35 if its own `sel.oof_nll_H35`
  is strictly lower than d*'s, else H35v4 of d*. Calibration quantities only.
- **Dev (exploratory, 16 U1 datasets, W6a):** gated − H35v4(d*) pooled ΔR@1 +0.0018 [−0.0000, +0.0036], worst dataset
  −0.0006 (ungated U1: worst −0.0073, nord-tw s2); the gate chose U1 on 13/17 cells.
- **H46 (confirmation v3, every U1 cell of W6b: oxford:alt3, boreas:24-28, nord-tw s8, s9, nusc:bos,sg-one):** the gated
  choice is non-inferior to H35v4(d*) on EVERY U1 cell — point estimate ΔR@1 >= −0.005 and, on cells with >= 10 test units,
  one-sided 95 % lower bound > −0.02. Descriptive: per-cell Δ, which arm the gate chose, pooled Δ (no pooled claim).
- Evaluated by `research/audit/stats_e53.py` (section H46), same bootstrap machinery as H40.

## PROTOCOL v5 — E54 / H47 (locked 01/12 ~17:05 UTC, before any confirmation-v4 cell was run)

*Origin: autonomous overnight loop (user 01/12, `ke_hoach/VONG_TU_DONG_01_12.md`). The calibration pilot T3 (w7y,
`research/reports/W7_PILOTS_2.md`) met its pre-set pilot rule (T3 − T2 advantage > 0 on 7/10 datasets, mean +0.0016); X2, X3,
X4 did not and are not tested further. One exploratory dev test cell (4s2 NetVLAD) was run while writing the code.*

- **Experiment E54** (`hmmloc/exp/e54_t3.py`): fixed-kernel HMM of the W7 pilots (kernel, β by calibration event NLL), exact
  fixed-lag posteriors at lags {0, 1, 2, 3, 5, 10}. T2 = first lag with local confidence ≥ θ, θ ∈ conformal.THETAS chosen on
  calibration by the advantage (E53 rule). T3 = first lag with detector P(wrong) ≤ p; logistic detector on 5 decision-time
  features (module docstring) fitted on all calibration frames × lags; p ∈ {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5}
  chosen on calibration by the advantage of CROSS-FITTED calibration scores. Test: Δ = advantage(T3) − advantage(T2) against
  the test fixed-lag curve (accuracy minus the curve interpolated at the rule's mean delay); paired cluster bootstrap over test
  units (sequences, or 50-frame blocks when < 10), the curve recomputed per replicate.
- **Confirmation set v4 (never evaluated before):** `oxford:alt4` = 7 Oxford traversals used by no earlier set (rule in
  `hmmloc/data.py` TRAV_QUERIES_ALT4: the 14 left, sorted by name, every 2nd), × {(netvlad, salad), (salad, netvlad)};
  `boreas:28-30` (query traversals 28–29, never used) × {(netvlad, cosplace), (cosplace, netvlad)}; `nord-tw` seeds 10, 11 and
  `nordseg1-tw` seed 5 (new time-warp realisations, weaker novelty: same images as earlier seeds) × {(netvlad, salad),
  (salad, netvlad)}. 10 cells, 4 datasets (oxford, boreas, nord-tw, nordseg1-tw; dataset value = mean Δ of its cells).
- **H47:** T3 has a larger advantage than T2 on the confirmation set v4: Δ > 0 on >= 3 of the 4 datasets AND the
  DerSimonian–Laird pooled Δ over the 4 datasets (SE from the bootstrap, floor 1e-3) has a 95 % CI lower bound > 0.
  Secondary (reported, no verdict): the two real-new datasets (oxford, boreas) alone; the 20 dev cells of the pilot on test
  (exploratory [S], `research/audit/stats_e54.py`).

### PROTOCOL v5 addendum B1 — C4: replication of the final method on confirmation set v4 (locked 01/12 ~17:20 UTC, before any E53 run on v4)

- **Cells (E53 code unchanged, full mode, wave W11):** `oxford:alt4` × {netvlad, cosplace, salad, megaloc}; `boreas:28-30` ×
  {netvlad, dinov2, cosplace}; `nord-tw` seeds 10, 11 × {netvlad, salad, cosplace, megaloc}; `nordseg1-tw` seed 5 × {netvlad,
  salad} (the W6b descriptor sets, on the v4 data). No U1 cells (E53 defines no U1 descriptor set for these datasets).
- **C4** (same rule as C3): H35v4 non-inferior to the single image (one-sided 95 % lower bound of ΔR@1 > −0.005) on every
  non-saturated cell with >= 10 test units, and point estimate >= −0.005 on every cell.
- **C4b:** DerSimonian–Laird pooled ΔR@1(H35v4 − single) over the 4 v4 datasets has a 95 % CI lower bound > 0.
- Descriptive: T2 advantage, conformal coverage at α = 0.1 (H44 analogue), lag-2 gain. Evaluated by `stats_e53.py`
  (sets "conf4").

### PROTOCOL v5 addendum C1 — H48: calibration-gated T3 on confirmation set v5 (locked 01/12 ~22:05 UTC, before any v5 run)

*Origin: H47 (T3 vs T2) was NOT supported on v4 (F50): T3 helps weak descriptors and is neutral / slightly negative on strong
ones. Exploratory re-analysis of the stored E54 cells (dev and v4, so v4 is no longer a clean test for this rule): choosing per
cell the rule with the larger CALIBRATION advantage gave Δ > 0 on 8/10 dev and 3/4 v4 datasets with none negative.*

- **Rule T3g (per cell, calibration only):** use T3 if its cross-fitted calibration advantage (`calib.adv_p_cv[p*]`) is strictly
  larger than T2's calibration advantage (`calib.adv_theta[θ*]`), else T2. Test Δ = advantage(T3g) − advantage(T2) = the E54 Δ
  when T3 is chosen, 0 otherwise (per-cell bootstrap SD of the E54 Δ when chosen, 0 otherwise).
- **Confirmation set v5 (never evaluated):** `oxford:alt5` = the last 7 unused Oxford traversals (`hmmloc/data.py`
  TRAV_QUERIES_ALT5), `nord-tw` seeds 12, 13 and `nordseg1-tw` seed 6 (new time-warp realisations, weaker novelty), each ×
  {(netvlad, salad), (salad, netvlad)}: 8 cells, 3 datasets. E54 code unchanged.
- **H48:** Δ ≥ −0.002 on every v5 dataset AND the DerSimonian–Laird pooled Δ over the 3 datasets (conservative SE) has a 95 % CI
  lower bound > 0. Evaluated by `research/audit/stats_e54.py` (section H48).

### PROTOCOL v5 addendum D1 — V8 calibration pilots and their decision rules (locked 02/12 ~03:40 UTC, before any V8 run)

*Origin: `ke_hoach/KE_HOACH_V8.md` (review of the user-supplied Roadmap V7 against F01–F55). Pilots are level [P]: CALIBRATION
rows only, cross-fitted by sequence (2 folds unless a cell has < 4 calibration sequences, then leave-one-sequence-out); no test
row is loaded (the `calib_only` hygiene of `hmmloc/exp/w7_x2.py`). No claim beyond [P] until a PROTOCOL v6 test on new data.*

- **Pilot cells:** the 20 W7 cells = {4s2, 4s3, cmu, rc, oxford, brisbane, msls-cph, kitti, nord, stlucia} × {netvlad, salad};
  D3 adds megaloc where available. Dataset-level summaries average the cells of a dataset; "≥ 2/3 datasets" = ≥ 7 of 10
  (non-saturated datasets only: calibration single-image R@1 < 0.99 on both folds; saturated ones are reported, not counted).
- **HMM arm of every pilot:** the fixed-kernel τ-HMM of `research/pilots/v3_pilots.py` (`choose(B)`: kernel, τ, β by labelled
  calibration NLL within the fitting fold), causal; lag-2 reported as secondary. Same arm for all variants of a pilot.
- **D1 error anatomy** (descriptive): per frame, error type near (pred within 3·tol of truth) / far, signed along-track offset in
  node units, error-run length, frames to recover; single image vs HMM. Opens P7 iff error runs ≥ 10 frames hold ≥ 30 % of the
  HMM errors on ≥ 1/3 of the cells; opens P9 iff near errors are ≥ 50 % of the HMM errors of salad on ≥ 2/3 datasets and P1
  removes < 1/2 of them.
- **D2 oracle family switching** (descriptive upper bound): per 50-frame block, the best of the fixed / IMM / V1 / AR / M0 family
  posteriors. Opens P8 iff the oracle exceeds the best single family by ≥ +0.01 R@1 on ≥ 2/3 datasets; otherwise online BMA,
  switching HMMs and a unified adaptive HMM (V7 C1/C2/C5) are STOPPED.
- **P1 MBR decoding (candidate H49):** ĵ_t = argmax_j Σ_{k ∈ near(j)} p_t(k) (`near` = the benchmark's own tolerance matrix,
  no parameter), applied to the HMM posterior and to the single-image τ-softmax. GO iff ΔR@1(MBR − argmax, HMM causal) > 0 on
  ≥ 2/3 datasets, dataset mean ≥ +0.003 and no dataset < −0.002.
- **P4 supervised nuisance-subspace projection (upper bound):** nuisance directions = top-k principal directions of q − r_true
  on fold A (k ∈ {8, 16, 32, 64, 128}, shrinkage ∈ {0.5, 1}; chosen by fold-A NLL of the HMM), descriptors re-normalised after
  projection, evaluated on fold B and vice versa. GO for P5 iff HMM R@1 gains ≥ +0.01 on ≥ 2/3 datasets.
- **P5 pseudo-label projection (zero query labels):** as P4, pairs = (q_t, argmax smoothed posterior) of frames whose lag-10
  smoothed max-posterior ≥ 0.9 under the fold's own label-free HMM (kernel / τ / β from P6's label-free rule, or from fold A if
  P6 is not ready — then reported as "kernel-labelled"). GO iff it recovers ≥ 50 % of P4's gain on ≥ 2/3 datasets and no
  dataset loses more than 0.005.
- **P6 label-free kernel / selection (plan B(c)):** kernel, τ, β set by the leave-one-dataset-out rule (median of the other
  nine datasets' calibrated choices, in map units). GO iff R@1 ≥ calibrated − 0.005 on ≥ 2/3 datasets.
- **P3 sequence-level risk control** (re-analysis of stored X3 outputs): GO iff the bound holds on ≥ 18/20 cells AND the commit
  rate exceeds T2's at the same nominal risk.
- **P7 / P8 / P9** are run only when opened as above; their own rules are locked in a further addendum before they run.
- Results go to `research/reports/V8_PILOTS.md`; every negative is reported as run.

#### Addendum D1 erratum E1 (02/12 ~04:30 UTC, before any P4/P5/P6 run beyond the two validation cells)

*Trigger, disclosed: on the two local validation cells (4s2 netvlad, msls-cph salad) the locked P4 rule chose k / s by the
NLL of the SAME fold-A pairs the nuisance directions were learned from; projecting those directions removes exactly those
pairs' differences, so fold-A NLL collapsed (0.70 → 0.005, 0.76 → 0.04) and every fold chose the largest k = 128, s = 1. The
rule is degenerate by construction, not merely unlucky. Out-of-fold numbers of the two cells were seen by the coordinator
(4s2: HMM +0.004, msls: +0.006); they are kept as validation runs and RE-RUN under the corrected rule like every other cell.*

- **P4 (corrected):** inside the fitting fold A, split its calibration sequences (or, with one sequence, its frames into two
  contiguous halves) into A1 / A2. Nuisance directions are learned on A1 pairs; k, s, τ, kernel, β are chosen by the HMM NLL
  on A2 with the A1 directions; the directions are then re-learned on all of A with the chosen k, s, and evaluated on fold B.
  Gate unchanged.
- **P5 (clarified):** "smoothed max-posterior ≥ 0.9" means the benchmark's own confidence, i.e. the lag-10 smoothed posterior
  mass on near(argmax) (the `cf` of `hmmloc/exp/bench.py`, the quantity T2 thresholds), not the single-node probability; the
  single-node variant is reported as secondary. k*, s* = median of the corrected P4 choices of the other datasets. Gate
  unchanged.
- P6 and all other D1 rules unchanged.

### PROTOCOL v5 addendum D2 — opened pilots P7 and P9 (locked 02/12 ~06:15 UTC, after the D1 gate opened them, before any P7/P9 code exists)

*Origin: D1 (W15) opened both (`research/reports/V8_PILOTS.md`). Level [P], calibration only, cross-fitted exactly as D1 (same
folds, same fixed-kernel τ-HMM arm of `research/pilots/v8_diag.py`, same cells). Lesson carried in from P4: a change that
improves single-frame evidence can hurt the HMM, so every rule below is judged on the HMM, not on the single image.*

- **P7 latent reliability (factorial HMM, state (x, r), r ∈ {reliable, corrupted}):** emission e_t(x)^β when r = reliable and
  a flattened e_t(x)^(β·λ) when r = corrupted, λ ∈ {0, 0.1, 0.3}; r is Markov with stay probabilities p_rr ∈ {0.9, 0.97, 0.99},
  p_cc ∈ {0.5, 0.8, 0.9, 0.97}; x-transition unchanged. Grid chosen by fitting-fold HMM NLL together with the arm's own
  kernel / τ / β choice (no separate re-tuning of the baseline). Cells: the 20 D1 cells. **GO** iff ΔR@1 (P7 − arm, causal)
  > 0 on ≥ 7/10 non-saturated datasets, dataset mean ≥ +0.003, no dataset < −0.002, AND ΔNLL ≤ 0 on ≥ 7/10. Secondary
  (descriptive): the same on the 8 cells where D1 found ≥ 30 % of errors in runs ≥ 10.
- **P9 HMM-guided local geometric verification (SALAD cells of the 6 near-error-dominated datasets 4s2, 4s3, cmu, oxford,
  brisbane, msls-cph, where images are available on Kaggle; datasets without images are reported as not run):** at each
  frame, the K = 5 most probable nodes inside near(argmax) of the causal HMM posterior are matched against the query with
  SuperPoint + LightGlue (the F39 / E44 v2 pipeline); inlier counts enter as an additional emission term with the F39
  likelihood form, its weight chosen on fitting-fold NLL. Budget arms: every frame, and the F39 VoI@1/3 schedule. Control
  (fair-candidate protocol of F33/F39): the same matcher budget spent on the single image's top-K. **GO** iff, at the VoI@1/3
  budget, HMM+geometry beats the arm by ≥ +0.01 R@1 on ≥ 4 of the run datasets AND beats single+geometry at the same budget
  on ≥ 4 of them.

#### Addendum D2 erratum E2 (02/12 ~06:40 UTC, before any P7 run beyond the two validation cells)

- P7 emission scale (unspecified in D2): each r-branch emission is normalised over x per frame (e^β and e^(βλ) as softmaxes
  at τ/β and τ/(βλ)), so the reliability posterior does not depend on an arbitrary score offset. "Chosen together with the
  arm's own choice" = the arm's kernel / τ / β are kept fixed and only λ, p_rr, p_cc are chosen on the fitting fold.
- Disclosed: on the two validation cells (4s2, cmu NetVLAD) every fold chose p_rr = 0.9 (grid edge) and λ at an edge. The
  locked grid is kept for the gate; no grid change after seeing results.

## PROTOCOL v6 — pre-registered confirmation on G1 (locked 02/12 ~08:20 UTC, before ANY retrieval / HMM / recall computation on G1)

*Origin: F57 (W16 + G2): with CaseVPR's own CaseNet descriptor, H35v4 beat CaseVPR end-to-end on seen cells (+0.022
calibrated, 11/4/1 datasets). V8 pilots (F56) produced no new component, so v6 tests the FINAL method (D34/D35) and the
same-descriptor comparison on data no method has touched. Evidence target [V].*

- **Data G1:** `hmmloc/data.py` `TRAV_QUERIES_G1` = the 12 full Glen Shields loops of Boreas Road Trip 2024–25
  (`acc21/boreas-vpr-dump-v6`, research/data/G1_NEW_DATA.md); map = boreas-2020-11-26-13-58; calibration = the
  load_traversals rule (traversals 0, 3, 6, 9 → 4 calibration, 8 test). Cell syntax `boreas:g1`, seed 0. Tolerance and
  heading rule = existing Boreas (10 m, 30°, heading from trajectory). The 2 partial night drives are NOT part of v6.
- **Code:** E53 (`hmmloc/exp/e53_v4.py`) unchanged, full mode; CaseVPR end-to-end = the G2 kernel outputs (every grid config
  precomputed without scoring) scored by `research/audit/g2_casevpr_compare.py`; `casevpr_cal` = config with the best
  CALIBRATION R@1 (rule of G2). Statistics: paired cluster bootstrap over test units (`stats_w1.units`: 8 test sequences <
  10 → 50-frame blocks; dependence caveat reported), B_REP, rng 0.
- **Descriptors:** primary {netvlad, salad, megaloc, casenet}; descriptive {cosplace, dinov2, mixvpr}.
- **C5 (replication of the final method):** on every primary cell, H35v4 (causal) non-inferior to the single image (one-sided
  95 % lower bound of ΔR@1 > −0.005) AND point estimate > 0 on ≥ 3 of the 4 primary cells.
- **H49 (same-descriptor sequence model, primary new claim):** on the casenet cell, ΔR@1(H35v4 causal − CaseVPR end-to-end
  calibrated) has a 95 % CI lower bound > 0. Secondary: the same vs CaseVPR official defaults; H35v4 lag 2.
- **Descriptive:** T2 advantage, conformal coverage at α = 0.1, per-condition (snowfall 2025-02-15 vs others) breakdown,
  night drives (frames with ≥ 1 positive) reported separately.
- One run per cell; failures re-run identically; any deviation recorded as an erratum before reading results.

#### PROTOCOL v6 erratum E1 (02/12 ~08:45 UTC, before any G1 result exists or is read)

Commit 81c166a (the v6 lock), from which wave W20 was built, accidentally included the performance agent's
work-in-progress dispatch code in `hmmloc/hmm.py`, `hmmloc/smooth.py` and the new `hmmloc/lanes.py`. The agent reports it
bit-identical to the previous code: `tests/test_hmm_core.py`, `tests/test_forward_bitwise.py` and
`tests/test_e53_core.py` pass, and the E53 4s3 NetVLAD and v8-arm outputs are byte-identical. E53's own per-family
self-check (FAMCHECK) and the R0 replication logic are unchanged.

W20 therefore runs the locked method, and no rule changes; the only effect is about 25 % longer run time. The final
perf code will be accepted only with `tests/test_speed_exact.py`. Any v6 cell can be re-run on the old code
(`git show 1727ca8:hmmloc/...`) if a reviewer asks.
- E1 verification (02/12 ~09:00 UTC, still before any G1 result): on `boreas:8 netvlad 0` (calibration rows only, M = 6469,
  K = 7/8), 28 outputs of 81c166a hash-identical to the previous hmm.py / smooth.py. These are the `Bench.run` posteriors
  of the 8 E53 families on 3 traversals, the V1 forwards at γ 1 and 4, and `smooth.fixed_lag` at lags 0/1/2/3/5/10 for all
  9 families. Every HMM path E53 uses on a Boreas cell is therefore unchanged.

### PROTOCOL v6 addendum A — pilot P10: calibration-gated HMM-guided geometry (locked 02/12 ~10:40 UTC, before any P10 code)

*Origin: P9 (F56) helped where the HMM leaves near errors (4s2 / 4s3 / cmu +0.012 … +0.038) and hurt slightly where it is
saturated (≤ −0.004). The calibration-gate pattern worked twice before (H46 for U1, H48 for T3).*

- **Data and pipeline.** Same datasets, folds and geometry pipeline as P9 (`research/pilots/v8_p9.py`, cached pairs
  reused): {4s2, 4s3, cmu, oxford, brisbane, msls-cph} × {salad, netvlad}. Calibration only; level [P].
- **Gate (cross-fitted).** Geometry (VoI@1/3 budget) is switched on for fold B iff its advantage over the HMM arm on fold A
  is > 0, and vice versa. With leave-one-sequence-out folds, the advantage is the mean over the other folds.
- **GO** iff all three hold:
  - gated − HMM ≥ −0.002 on every dataset (per descriptor);
  - the dataset mean of gated − HMM ≥ +0.005;
  - gated − HMM ≥ +0.01 on ≥ 1/3 of the dataset × descriptor cells.
- **If GO.** The component enters the PROTOCOL v7 confirmation on new data (track G3); otherwise it is reported as a
  negative.

## PROTOCOL v7 — pre-registered confirmation on G3 (locked 03/12, before ANY retrieval / HMM / recall computation on G3)

*Data `research/data/G3_NEW_DATA.md`: 19 never-evaluated Boreas Road Trip 2024–25 sequences, public. Off-map rule = the
standard one: frames without any map positive (10 m, 30°) are excluded from R@1 (`Bench.evaluate`), and off-map frames
are reported descriptively.*

- **Sets and splits** (`hmmloc/data.py` `TRAV_QUERIES_G3`, `G3_MAPS`; cell syntax `boreas:<set>`, seed 0; calibration
  = query traversals k % 3 == 0):
  - `g3p`: Glen Shields map (2020-11-26), 10 partial loops — 5 snowfall (2025-02-15), 5 sun (2025-02-22).
  - `g3n`: new map 2024-12-05-14-12 (day); queries 2 dusk + 2 night (2024-12-23). The calibration is 16-27 (dusk) and
    17-18 (night); the test is 16-44 (dusk) and 17-01 (night).
  - `g3a` / `g3b`: new routes A / B (maps 2024-12-03-13-13 / 13-34); 1 calibration and 1 test traversal each.
- **Code:** E53 at HEAD (bit-exact speed-up `ca5a33e`, `tests/test_speed_exact.py`), full mode. CaseVPR end-to-end = the
  G2 kernel with every grid config, scored as in H49 (`casevpr_cal` = best calibration R@1).
- **Descriptors:** primary {netvlad, salad, megaloc, casenet}; descriptive {cosplace, dinov2, mixvpr}.
- **C6 (replication across conditions):** on every primary cell of every set, the one-sided 95 % lower bound of
  ΔR@1(H35v4 − single) is > −0.005, AND the point estimate is > 0 on ≥ 12 of the 16 primary cells.
- **H50 (same-descriptor vs CaseVPR, across sets):** on the casenet cells, the DerSimonian–Laird pooled ΔR@1(H35v4 causal −
  CaseVPR end-to-end calibrated) over the 4 sets has a 95 % CI lower bound > 0, and no set has a point estimate < −0.005.
- **Statistics:** paired cluster bootstrap over test units (blocks when there are fewer than 10 test sequences; caveat
  reported), B_REP, rng 0.
- **Calibration-gated geometry (P10):** if P10 is GO, it is added by a separate addendum before any geometry run on G3.
- **Descriptive:** per-condition breakdown (snowfall / sun / dusk / night), T2, conformal coverage.

## PROTOCOL v7 addendum B — V9 pilot rules (locked 03/12 ~18:00 UTC, before ANY V9 computation; plan `ke_hoach/KE_HOACH_V9.md`)

General: pilots use calibration sequences only (cross-fitted, addendum D1 hygiene) or are DESCRIPTIVE [S] comparisons on
dev cells whose test results were already seen (incl. G1 / G3, which are no longer confirmation data). No V9 pilot may
read G4 (V9-8) recall. Hyper-parameters of every learned model are chosen on calibration with a grid written in the
pilot's code BEFORE its first run. Every negative is reported as run. "Dataset-level" = mean over the dataset's cells.

- **V9-1 (structure vs learning, descriptive [S]).** Learned sequence models L1 (SeqNet S5, B12), L2 (causal temporal
  transformer, L ∈ {5, 10}), L3 (L2 + projection fine-tune), each trained on the cell's calibration sequences only; the
  model reported per cell is the one with the best calibration cross-fit R@1. Primary descriptors netvlad, salad,
  megaloc, casenet on every non-saturated dev dataset that has E53 results. GO for H51 in PROTOCOL v8 iff H35v4 ≥ best
  learned (dataset-level test R@1) on ≥ 2/3 of datasets AND Spearman(margin, shift) > 0, shift = single-image R@1 on
  calibration − on test. STOP-reframe iff learned > H35v4 on > 1/2 of datasets.
- **V9-2 (HMM on CaseVPR sequence descriptors, descriptive [S]).** Descriptor `caseseq` = CaseVPR's own causal 5-frame
  sequence descriptor (official pipeline; dump validated against the original forward). E53 unchanged. GO for H52 iff
  H35v4(caseseq) − CaseVPR end-to-end calibrated (G2 decisions) > 0 on ≥ 2/3 of datasets. Also reported: ρ̂ and β∞ of
  caseseq vs casenet (T1 check: ρ̂(caseseq) > ρ̂(casenet) predicted).
- **V9-3 (filter-in-the-loop emission learning, [P]).** Train W (d → k, PCA init) and τ by maximising the exact log
  forward likelihood of the GT path on calibration sequences of OTHER datasets (leave-one-dataset-out, per descriptor);
  evaluate on the held-out dataset's calibration with the v8_diag cross-fit folds against H35v4 on the same folds.
  GO iff mean gain > 0 with gain > 0 on ≥ 2/3 of datasets and no dataset < −0.005. STOP iff no dataset > +0.005.
- **V9-4 (multi-experience emission, [P]).** Step 1 (calibration only): phi coefficient of single-image errors between
  map traversals A and B on the same query frames (φ_AB) vs lag-1 temporal phi within map A (φ_t). Gate to step 2 iff
  median φ_AB ≤ 0.5 × median φ_t over cells; STOP iff > 0.8 ×. Step 2: map-U1 (conditional logit over maps, NLL-gated
  like H46) cross-fit vs single-map H35v4: GO iff > 0 on ≥ 2/3 of cells and none < −0.005.
- **V9-5 (hierarchical geometry gate, exploratory on stored P10 outputs).** Fold advantages shrunk to the descriptor level
  (DerSimonian–Laird across datasets); geometry on iff the shrunk one-sided 90 % lower bound > 0. Candidate for PROTOCOL
  v8 iff all three locked P10 criteria pass; labelled exploratory (P10 outputs already seen).
- **V9-6 (mechanistic gain predictor, descriptive).** Generative evidence model fitted on calibration per dev cell
  (accuracy, error run-length distribution, ρ̂, off-map rate, node offset of errors) → simulated HMM gain. Locked
  criterion as D4: leave-one-dataset-out R² ≥ 0.5 against the observed test gain (registry). R² < 0.3 = STOP.
- **V9-7 (additional end-to-end SOTA, descriptive [S]).** ≥ 2 published sequence methods with public code + weights,
  run end-to-end on images of dev cells with the authors' settings and with one calibration-chosen configuration
  (grid in code before the run). Primary contrast: H35v4 on the method's own frame descriptor minus the method's
  calibrated end-to-end result, DL-pooled over datasets.
- **V9-8 (G4).** Data selection rule (which NCLT sessions, map, calibration / test split) is written into PROTOCOL v8
  from poses / metadata only, BEFORE any descriptor of G4 is compared with any map. PROTOCOL v8 (C7 + every V9
  component that passed its gate above) is locked before any G4 recall is computed.
- **V9-9 (Pareto).** Descriptive timing; no gate.

## PROTOCOL v8 — pre-registered confirmation on G4 (NCLT, outside Boreas) (locked 03/12 ~23:35 UTC, before ANY G4 query descriptor is compared with any map and before any G4 recall)

*Origin: addendum B (V9-8). Data `research/data/G4_NEW_DATA.md` (selection R1–R5 from GT poses only, fixed before any G4
image or descriptor existed). G4 is the first never-evaluated set outside Boreas: a different platform (Segway), camera
(Ladybug3 Cam5), environment (university campus, indoor/outdoor transitions) and season range (Jan–Nov 2012). Evidence
target [V].*

- **Data G4** (`hmmloc/data.py` `TRAV_QUERIES_G4`; cell syntax `nclt:g4`, seed 0): map 2012-01-08 (the 5730 frames of
  `nclt-vpr-dump`, same order); 15 unused sessions in time order, calibration iff k % 3 == 0 → 5 calibration (01-15, 02-05,
  02-19, 04-29, 08-20), 10 test (01-22, 02-02, 02-12, 02-18, 03-17, 03-25, 05-11, 06-15, 09-28, 11-17). Positives and
  heading = the existing `load_traversals("nclt")` rule (10 m, 30°). Off-map rule = the standard one (as v7): frames with no
  map positive are excluded from R@1 by `Bench.evaluate`; the off-map fraction is reported descriptively.
- **Map extraction (decided before any comparison):** the V9-8 re-extraction check showed NetVLAD map descriptors from the
  old L4 dump differ from an RTX PRO 6000 re-extraction (cosine ≥ 0.990, mean 0.9965; the other five descriptors ≥ 0.9997,
  CaseNet 0.99998). So the map 2012-01-08 is RE-EXTRACTED for all 6 descriptors and CaseNet on the same RTX setup and
  kernels as the G4 queries, and `nclt:g4` reads only that map. Every G4 cell therefore has map and queries from one
  hardware / software setup. The old `nclt` dev cells are unchanged (bit-identical load, tested).
- **Code:** E53 (`hmmloc/exp/e53_v4.py`) at HEAD, full mode. The E53 path is unchanged since the v7 lock (9c35e57); the
  only `hmmloc/` changes since then are additive loader entries (`stream_desc` is the identity for every descriptor used
  here). CaseVPR end-to-end = the G2 kernel, every grid config precomputed without scoring (as G3), scored as in H49/H50;
  `casevpr_cal` = the config with the best CALIBRATION R@1 (ties: grid order); `casevpr` = official 5|4|5.
- **Descriptors:** primary {netvlad, salad, megaloc, casenet}; descriptive {cosplace, dinov2, mixvpr}.
- **C7 (replication outside Boreas):** on every primary cell, the one-sided 95 % lower bound of ΔR@1(H35v4 causal − single
  image) is > −0.005, AND the point estimate is > 0 on ≥ 3 of the 4 primary cells.
- **H53 (same-descriptor vs CaseVPR, outside Boreas):** on the casenet cell, ΔR@1(H35v4 causal − CaseVPR end-to-end
  calibrated) has a 95 % CI lower bound > 0. Secondary: the same vs CaseVPR official defaults; H35v4 lag 2 vs both.
- **Statistics:** paired cluster bootstrap over test units (`stats_w1.units`; G4 has 10 test sequences, so the units are
  the sequences themselves, not 50-frame blocks), B_REP = 2000, rng 0. If the unit count is below 10 for any reason, the
  block rule applies and the dependence caveat is reported.
- **Descriptive (no gate):** T2 advantage; conformal coverage at α = 0.1; per-season breakdown of the test sessions
  (winter 01-22 … 03-25; spring/summer 05-11, 06-15; autumn 09-28, 11-17); off-map fractions. Also a DerSimonian–Laird
  pool of ΔR@1(H35v4 causal − CaseVPR calibrated) over all never-evaluated sets so far (G1, the 4 G3 sets, G4). This is
  descriptive only, because G1 and G3 were already read.
- **V9 components** (addendum B: v8 = C7 + every V9 component that passed its gate). Verdicts at lock time, by the locked
  rules (`research/reports/V9_*.md`):
  - V9-1 (H51): **NO-GO** (`V9_1_LEARN.md`, 70 cells): H35v4 ≥ best learned on 18/19 datasets, but Spearman(margin,
    shift) = −0.204 ≤ 0 → not added.
  - V9-2 (H52): **NO-GO**, fixed arithmetically (at most 11 of 17 datasets can be > 0; 12 needed) → not added.
  - V9-3 (learned emission): **not GO**. Four complete datasets are already below −0.005, which the GO rule forbids;
    the final STOP/NO-GO wording is pending the last cells → not added.
  - V9-4 (map-U1): step 1 gate open (0.452); step 2 pending. **Not applicable to G4**: the G4 rule fixes ONE map
    (2012-01-08), and a second map would cost a query session that the pose-only selection did not set aside. If step 2
    is GO, map-U1 goes to the next confirmation set → not added.
  - V9-5 (hierarchical geometry gate): **not a candidate** (locked P10 criterion c1 fails: 4s2 SALAD −0.0116) → not added.
  - V9-6 (mechanistic predictor): **STOP** (LODO R² 0.081) → nothing to add (descriptive track).
  - V9-7, V9-9: descriptive, no component.
  - **v8 therefore = C7 + H53, with the final method H35v4 unchanged.**
- One run per cell; failures re-run identically; any deviation is recorded as an erratum before reading results.

## PROTOCOL v8 addendum C — V10 pilot rules (locked 04/12 ~14:40 UTC, before any V10 number was read; plan `ke_hoach/KE_HOACH_V10.md`)

Level [P]: calibration traversals only; cells, folds, map B and the reference arm = V9-4 step 2 (22 cells with a result,
`research/pilots/out_v9/multimap/summary_s2.json`), code `research/pilots/v10_mexp.py`. E53 (H35v4) runs unchanged.
One validation cell (stlucia/netvlad fold 0) was executed for the code check (D36) before this lock; its or2 / zl numbers
were not read before the lock. Its single arm must equal the stored V9-4 single arm (bit-identity check of the current code).

* **V10-A (or2, multi-experience HMM by state augmentation).** Δ(cell) = or2 H35v4 − stored single-map H35v4, causal R@1
  pooled over the evaluation folds. **GO iff Δ > 0 on ≥ ⌈2n/3⌉ of the n cells and no cell Δ < −0.005; STOP iff mean Δ ≤ 0
  and fewer than n/3 cells positive; else NO-GO.** Descriptive: Δ vs ungated map-U1 (AND-fusion), by group.
  If GO: lock or2 as a new optional component (gated by nothing but availability of a second map traversal) for the next
  never-evaluated set (G5), never re-tested on calibration.
* **V10-B (zl, zero-query-label calibration).** E53 fitted on map traversal B used as query against map A (labels from map
  poses only); evaluated on the fold's evaluation rows. Δ(cell) = zl − stored single-map H35v4 (labelled cross-fit).
  **Non-inferior (GO) iff Δ ≥ −0.005 on ≥ ⌈2n/3⌉ cells and mean Δ ≥ −0.005; else NO-GO.**
* Failed runs are re-run identically once; a cell still failing counts as a failure for GO (not dropped).

## PROTOCOL v8 addendum D — V10-C, V10-A2, V10-A3 (locked 04/12 ~16:40 UTC, before any of these arms was run beyond one validation cell)

Level [P], calibration rows only, E53 unchanged (sticky arms: kernel wrapper documented in `research/pilots/v10_mexp2.py`).
Decision rule for every arm below (same as V9-4 step 2 / V10-A): **GO iff Δ > 0 on ≥ ⌈2n/3⌉ of the n cells with a result
and no cell Δ < −0.005; else NO-GO.** A job that fails twice counts as a missing cell (reported).
* **V10-C** (`research/pilots/v10_fuse.py`): two descriptors fused inside the HMM, v8_diag folds. Pairs (weaker, stronger)
  fixed a priori: (netvlad, salad), (salad, megaloc), (megaloc, casenet). Δ_OR = OR − single(stronger), Δ_AND = AND −
  single(stronger); verdict per pair and pooled over pairs. Descriptive: OR − AND, OR − best single (chosen on test: label).
* **V10-A2** (`v10_mexp2` or2s): sticky K = 2 multi-experience HMM, eps = 0.05 fixed a priori. Δ vs stored single-map H35v4.
* **V10-A3** (`v10_mexp2` or3 / or3s): K = 3 experiences (A + 2 best-covering usable maps B), groups oxford, boreas:all,
  nclt; Δ vs single map A on the same K = 3 query set (s3).
Validation cell executed before this lock: stlucia or:netvlad+salad fold 0 (code check only).
* **D-ext (04/12 ~17:05 UTC, before any V10-C result was read):** V10-C datasets extended with boreas:g3n (night),
  boreas:g3a, boreas:g3b, boreas:8, nordseg1, nordseg5, oxford:alt, nord-timewarp, cmu-q3 (calibration rows only). The
  V10-C verdict is computed over ALL datasets with a result (original + extension), and separately over the original 16.
* **D-ms (04/12 ~17:10 UTC, before any multi-scale fusion run):** V10-C on multi-scale channels (GPU agent dumps
  megaloc518, salad518, megaloc224). Pairs (weaker, stronger) a priori: (megaloc, megaloc518), (salad, salad518),
  (megaloc224, megaloc), (salad518, megaloc518). Same rule as V10-C, per pair, over the datasets with a dump.

## PROTOCOL v8 addendum E — V11 W1 controlled interventions (locked 04/12 ~17:20 UTC, before any run; plan `ke_hoach/KE_HOACH_V11.md`)

Calibration rows, v8_diag folds, `research/pilots/v10_fuse.py`, descriptors d ∈ {salad, netvlad}, 16 V10-C datasets.
Reference = single:d (V10-C wave). Predictions written before any run:
* **I-dup** (channel duplicated, k = 2): OR (d with itself) is exactly the same model up to a 2-copy state space →
  predicted |Δ| ≤ 0.002 on ≥ 2/3 datasets. AND (d with itself) doubles the similarity; E53 re-fits τ, β → predicted
  |Δ| ≤ 0.002 as well (calibration absorbs the duplicate). A violation is reported as a finding ("the calibrated HMM
  double-counts a duplicated channel" / "OR state augmentation changes inference"), never by changing a threshold.
* **I-rand** (independent random channel, unit vectors, dim 256, seed 0): no place signal, near-zero correlation with
  errors. Predicted Δ ≤ +0.002 on ≥ 2/3 datasets for both AND and OR (low correlation alone creates no gain); a mean
  drop below −0.005 for OR is a finding about mixture dilution.

## PROTOCOL v8 addendum F — V12-T label-free evidence conditioning (locked 04/12 ~18:00 UTC, before any run beyond one validation cell)

Calibration rows, v8_diag folds, E53 unchanged, `research/pilots/v12_tf.py` (harness of V10-C). Transforms fitted on the
MAP descriptors only (no query, no label), hyper-parameters fixed a priori (ctr; pw k = 1024, shrinkage 0.1·mean λ;
dba k = 3, α = 3; rs window ±1 node, gap ≤ 3× median spacing). Cells = 16 V10-C datasets × {netvlad, salad, megaloc}.
Reference = V10-C single:<d> (same folds, same harness). **Rule per transform (pooled over descriptors, and per
descriptor): GO iff Δ > 0 on ≥ ⌈2n/3⌉ cells and no cell Δ < −0.005.** Written predictions: pw GO for netvlad (classic
retrieval gain survives the HMM), pw neutral/negative for megaloc (already whitened by training); ctr weaker than pw;
dba / rs NO-GO pooled (route smoothing duplicates the HMM's own temporal prior: evidence that is already "smoothed"
double-counts neighbours). A prediction miss is a finding. Validation cell: stlucia pw:netvlad fold 0 (code check only).

## PROTOCOL v8 addendum G — V12-G evidence-gated fusion (locked 04/12 ~19:15 UTC, after F69 was read, BEFORE any V10-C / V10-A2 / V10-ms / W1 summary was computed or read)

Motivation F69 (post hoc): state-augmented fusion helped where single-image evidence was weak. The gate is fixed here and
tested only on result sets not used to form it (the or2 / zl cells of F69-F70 are excluded from confirmation).
* **Gate (per cell, per fold f):** use the fused arm iff the single-image R@1 of the reference descriptor on fold f's
  FITTING rows is < θ = 0.80 (fixed, from F69); else the reference single arm. Single-image R@1 has no fitted parameter,
  so the fitting-row value equals the reference arm's `results.single` on the other folds' evaluation rows (pooled by n):
  no evaluation label of fold f is used.
* **Confirmation sets:** V10-C OR and AND (each pair; reference = single stronger), V10-ms OR and AND (D-ms pairs),
  V10-A2 or2s (reference = V9-4 single). Gated Δ = pooled(gated) − pooled(reference).
* **Rule per set:** GO iff gated Δ > 0 on ≥ ⌈2m/3⌉ of the m cells where the gate fires in ≥ 1 fold (m ≥ 3), and no cell
  (fired or not) has gated Δ < −0.005. m < 3 → "untestable". Ungated Δ reported beside it.
* **D-boq (04/12 ~19:20 UTC, before any BoQ result):** V10-C on the new BoQ (DINOv2) channel, 16 V10-C datasets with a
  dump; pairs (weaker, stronger) fixed a priori: (salad, boq), (megaloc, boq), with single:boq as reference for both
  (if single:boq < single:megaloc on a dataset the cell is still scored against boq: the pair order is not chosen on
  test). Same rule as V10-C; also enters V12-G (gate θ = 0.80 on single:boq fitting-row single-image R@1).

## PROTOCOL v8 addendum H — V12-N evidence dose-response (locked 04/12 ~19:40 UTC, before any run beyond one validation cell; plan `ke_hoach/KE_HOACH_DOT3.md` idea 16)

Calibration rows, v8_diag folds, E53 unchanged, `research/pilots/v12_tf.py` transforms nz05 / nz1 / nz2: every map and
query descriptor (L2-normalised) gets independent Gaussian noise of expected norm σ ∈ {0.5, 1, 2} (seed fixed per
episode), then is re-normalised. Cells = 16 V10-C datasets × {netvlad, salad, megaloc}. Within each run the structure
gain is G(σ) = H35v4 R@1 − single-image R@1 (same noisy evidence, pooled over folds); G(0) = V10-C single:<d>.
Written predictions (evidence-limited theory): **P1** G(0.5) > G(0) on ≥ ⌈2n/3⌉ cells; **P2** G(1) > G(0) on ≥ ⌈2n/3⌉
cells; **P3** (descriptive) the cells where G(2) < max(G(0.5), G(1)) form the majority (inverted U: when evidence is
almost gone, structure has nothing to integrate). P1 and P2 are scored GO / NO-GO; a miss is a finding.

## PROTOCOL v8 addendum I — R3-W1 synthetic benchmark with an exact oracle (locked 04/12 ~20:20 UTC, before any run beyond one validation configuration; plan «Kế hoạch đợt 3 hợp nhất» §8)

`research/pilots/r3_synth.py` (version r3synth-1; G0: edge-exact filter == brute-force Gaussian enumeration, mutation
test killed). Grid δ ∈ {0.5, 1, 1.5, 2, 3} × a ∈ {0, 0.3, 0.6, 0.9} × (K = 1; K ∈ {2, 4} × {ind, dup}); N = 60, T = 600,
leak 1e-3; β / β' and â fitted on calibration seeds 0–5 only; test seeds 1000–1019. Validation configuration executed
before this lock: δ 1.5, a 0.6, K 2, ind (code check). Written predictions:
* **P-I1 (T-A, duplicates):** naive-AND NLL at K = 4 dup > NLL at K = 1 on ≥ 2/3 of (δ, a) cells, while `cond`
  (copies dropped) is invariant (|ΔNLL| ≤ 0.01) on ≥ 2/3 → GO.
* **P-I2 (R3-G1 headroom, dependence):** at K = 1, oracle NLL ≤ 0.9 × tempered NLL in ≥ 2 dependence regimes a ≥ 0.6
  (headroom GO); `cond` captures ≥ 50 % of the tempered → oracle NLL gap on ≥ 2/3 of the a ≥ 0.6 cells (capture GO).
  Expected: headroom GO; capture NO-GO at a = 0.9 (node-level innovation drops the −a·e_{z_{t-1}} edge term) — that
  gap is what an edge-conditional TRACE estimator (plan idea 13) must close.
* **P-I3 (T-D, phase diagram):** at a = 0, K = 1, the R@1 gain oracle − single is largest at an interior δ (inverted U).
* **P-I4:** independent channels raise oracle R@1 (K = 4 ind > K = 1) and duplicates leave it flat (|Δ| ≤ 0.002), each
  on ≥ 2/3 cells.
Scored by `python3 -m research.pilots.r3_synth summary` (report `research/reports/R3_SYNTH.md`).
* **Addendum I2 (04/12 ~21:25 UTC, after F71 was read, before any edge_hat run):** arm `edge_hat` = edge-exact update
  with (â, δ̂) fitted on calibration seeds only (`fit_a`, `fit_delta`; copies dropped), same seeds/grid. **P-I5:** it
  captures ≥ 80 % of the tempered → oracle NLL gap on ≥ ⌈2n/3⌉ of the a ≥ 0.6, K = 1 cells (GO/NO-GO). Purpose: show
  that the exact conditional update is attainable from calibration data (the deployable TRACE-edge target), not only
  with oracle parameters. Validation before lock: estimator check only (δ 1.5, a 0.6: â 0.599, δ̂ 1.478), no edge_hat run.

## PROTOCOL v8 addendum J — R3 real-data transfer of F71: score innovation (locked 04/12 ~21:58 UTC, before any run beyond one validation cell)

`research/pilots/v12_tf.py` arm `inn:<d>`: Q'_t = Q_t − â·Q_{t−1} within each query sequence (first frame unchanged), R
unchanged, no re-normalisation, so every similarity becomes s_t − â·s_{t−1} (node-level innovation, the `innov` arm of
F71). â = lag-1 regression of map-centred similarities over consecutive FITTING rows of the fold (≤ 3000 pairs, seed 0),
clipped to [0, 0.95]; no label, no evaluation row. E53 unchanged (re-fits τ, β). Cells = 16 V10-C datasets ×
{netvlad, salad, megaloc}; reference = V10-C single:<d>. Rule as V12-T: per descriptor and pooled, GO iff Δ > 0 on
≥ ⌈2n/3⌉ cells and no cell < −0.005. Written predictions (from F71: the node-level innovation helps at weak/medium
signal and loses to tempering at strong signal): netvlad GO; megaloc NO-GO; pooled NO-GO. Validation cell: stlucia
inn:netvlad fold 0 (code check; â = 0.469 on its fitting rows).

## PROTOCOL v8 addendum K — V13 TRACE-edge: real-data transfer of the edge-exact update (locked 05/12/2026 ~17:30 UTC, before any real-data run)

`research/pilots/v13_trace.py` (version v13trace-1; G0 `python3 -m research.pilots.v13_trace test`: the O(nnz) edge
filter equals r3_synth.forward_edge to 1e-8, node arm equals forward_node, mutation (no stay factor) detected). Own
minimal harness, NOT E53: row-standardised similarities z_t, one chain transition fitted on fitting rows (arc-length
displacement of the positive-set centre), leak 1e-3, reset per sequence. Arms node / inn / edge share the transition and
the β grid {0.05 … 2}, β chosen by filtering NLL on fitting rows; (δ̂, â) fitted on fitting rows only (labels of fitting
rows = calibration). Cells = 16 V12 datasets × {netvlad, salad, megaloc}, v8_diag folds, R@1 pooled over folds.
Written predictions:
* **P-K1 (transfer):** edge R@1 − node R@1 > 0 on ≥ ⌈2n/3⌉ cells and no cell < −0.005 → GO (pooled over descriptors;
  per descriptor reported).
* **P-K2 (mechanism, edge term):** edge − inn > 0 on ≥ ⌈2n/3⌉ cells (same rule).
* Descriptive only: inn − node; â and δ̂ per cell; edge vs E53 H35v4 (different harness, never scored).
A NO-GO on P-K1 means the AR(1) state-specific nuisance model does not describe real similarity dynamics well enough
for the exact update to help; the result is reported either way.
