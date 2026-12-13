# PREREG_CSGC_V1 — Branch A (CSGC-KV), V0.4

threshold_version: csgc-prereg-v1
candidate: csgc-v1 (constants `PREREG_V1` in `code/csgc/codec.py`)
Frozen: 2026-12-13, before any A1-01 candidate run and before any GPU run. The SHA256 of this file is recorded in
`state/evidence/A0-02/prereg_lock.json`. A changed hash after a data run invalidates the run.

This is a NEW hypothesis. It is not a relabelled AKV result. K05_Q and K05_L remain genuine FAILs. No AKV document,
trace or result is used for fitting, selection or confirmation. The fresh-data firewall is A0-01.

## 1. Question and hypothesis
H-A: start from a static per-(layer, kv-head) range-calibrated 2-bit KV grid (the `static_calib` control that beat
AKV in K05_Q/L). A bounded, per-block, discrete V-code correction can reduce the held-out post-W_O/GQA attention-output
error below every same-byte control without overfitting the causal probes. The correction is fitted causally to the
total output error (it includes the key-induced term) and accepted only on disjoint causal validation, with exact
fallback.

## 2. Candidate (frozen; codec.py)
- Codec: KIVI-like reimplementation, copied from AKV. K is per-channel over sealed blocks of B=32. V is per-token in
  groups of G=32. The FP residual window is R=128 (bf16). The block seals right after query e_b+R. 2-bit primary.
- Frozen grid: the block min/max grid shrunk by static factors (aK, aV) per (layer, kv-head). The factors come from
  the grid {1.0, 0.9, 0.8, 0.7}^2 and are fitted offline on FIT documents only. The fit objective is head-local
  future-query output error with nearest-code runtime, the same procedure as AKV `static_calibration`. Base codes are
  the nearest codes, which makes the base exactly `static_calib`.
- Probes: a causal lattice of m_fit+m_val = 32 queries at e_b + k*floor(R/32), k=1..32, all at or before the seal.
  Odd k are FIT rows (m_fit=16). Even k are VALIDATION rows (m_val=16). All query heads of the GQA group are rows.
- Objective on fit rows: J(dz) = ||E0 + A (S*dz)||_F^2/||Y_fit||_F^2 + lam*||S*dz||_F^2/||V_B||_F^2, with lam = 0.01.
  - E0 = A(Vhat0 - V_B) + a_key, where a_key = Y(quantized block keys) - Y(original keys).
  - The context is the full hybrid cache with the true softmax denominator.
- Moves: dz is in {-1, 0, +1} per code, legal codes only. At most floor(rho*B*dv) nonzero moves, with rho = 0.125,
  per (layer, kv-head, block). The solver is an exact greedy budgeted coordinate method with max_rounds = 128 and is
  deterministic.
- Acceptance: d_r = per-validation-row improvement of the arm's own objective. Keep the correction iff it made at
  least one move and the one-sided 95% t-LCB of mean(d_r) > 0. Otherwise use the exact static_calib codes.
- No new decode op. No extra persistent bytes: the accept decision changes only code values. The probe queries are
  temporary encode workspace (at most 32·g·d bf16 per pending block, freed at seal). They are reported, not persistent.
- Disclosed design priors (not refitted on new data):
  - lam = 0.01 is carried over from the AKV K04 rescue selection (old dev docs). It is a fixed constant, never tuned
    in this branch.
  - B, R and G are the AKV codec constants.

## 3. Arms (identical grid layout, code count, fp16 scale/zero count, residual: identical physical bytes)
| arm | grid | codes |
|---|---|---|
| rtn | unclipped block min/max | nearest |
| static_calib | frozen calibrated | nearest |
| sc_separate (static_calib + OptR-separate) | frozen calibrated | same solver/budget/acceptance, target ignores key error (E0 = A(Vhat0-V_B)) |
| csgc (candidate) | frozen calibrated | total-error target (above) |
| shuffled (placebo) | frozen calibrated | as csgc, but a_key rows permuted within fit rows and within val rows (fixed seed) |

Diagnostics, A1 only, never a gate control:
- coupled_rtn: the AKV-like total-error correction on the UNCLIPPED grid, same solver.
- csgc_noval: csgc without validation, always accepted.

Strongest-control rule (preregistered and conservative): the strongest control is the arm among {rtn, static_calib,
sc_separate, shuffled} with the lowest mean primary metric on the EVALUATION set. It is chosen post hoc on that set,
which can only make the candidate's job harder.

## 4. Primary metric
Held-out post-W_O/GQA normalized distortion, `nmse_proj`:
- Per layer: sum over future queries t > first seal of ||sum_h e_{t,h} W_O,h||^2, divided by
  sum_t ||sum_h y_{t,h} W_O,h||^2.
- e is the output error of the streaming cache simulation against the FP teacher.
- Per document: the mean over layers.
- Gain = 1 - mean(cand)/mean(control) over documents. Statistics use the paired document bootstrap (10k resamples,
  seed 17) with a one-sided 95% LCB (the 5% quantile).

Secondary (descriptive):
- head-local NMSE with the K / V|K / cross decomposition;
- NLL/PPL on held-out C4 and WikiText-2 validation windows;
- fixed synthetic key-value retrieval (teacher-forced answer-token top-1);
- acceptance rate, moves, encode time and peak workspace.

## 5. Data splits
- A1-01 synthetic (`code/csgc/synth.py`, defaults frozen in `DEFAULT`):
  - A-T09: regime knob in {pos, zero, neg}, model seeds {11, 12}, doc seeds 1..16 per model (96 docs). Calibration
    fit docs use seeds 501..508 per model, a separate stream.
  - A-T10: model seed 21, doc seeds 1..12, fit 501..508. Cells:
    - (r, cond) = (2,1), (2,1000), (8,10)=default, (32,1), (32,1000);
    - (m_fit, m_val) = (4,4) and (32,32) at the default;
    - V-dominated error mix (beta=1.0, qmu=0.15).
  - A-T11: 300 random tiny problems, seed 7.
  - A-T12: perturbation docs (model 11, docs 1..3); shift setting shift=0.7 (model seed 31, docs 1..16, fit 501..508).
  - Excluded from every analysis: generator characterization ran on rtn/static_calib only (model seed 101, doc seeds
    1, 2, 1000, 1001), and one timing/smoke run used seed 999. Both happened before this freeze.
- A2-01 (Qwen2.5-0.5B, 1K context): `code/csgc/frozen_splits.json`, rule csgc-split-v1.
  - Source: C4 en validation shard 00000, which AKV never used.
  - Assignment: salted-hash buckets give 8 fit / 8 val / 8 heldout docs.
  - Overlap with the 346 AKV doc ids is 0. The job recomputes the split offline and must reproduce the frozen ids.
  - Fit docs serve static calibration only. Val docs are descriptive (acceptance/transfer check, no selection). The
    gate uses held-out docs only.
  - NLL extras: 8 WikiText-2 validation windows of 1024 tokens. Retrieval: 8 synthetic KV docs, seed 5003.
- A3+ must draw fresh docs that exclude every id used here (new PREREG addendum before running).

## 6. Gates (thresholds are fixed; never changed after seeing data)
### A-G0 (A0-01)
- Canonical evidence table.
- K05_Q and K05_L remain FAIL.
- Code map done.
- Fresh split with 0 overlap.
- Copies byte-identical.

### A-G1 (A0-02)
- The novelty memo verdict is GO or NARROWED-GO.
- This PREREG is hash-locked.
- The arms are frozen.
- NO-GO stops Branch A.

### A-G2 (A1-01, CPU)
PASS iff every item below holds.
- G2.1 correctness (all must hold):
  - decomposition identity relerr <= 1e-9 (fp64);
  - 100% legal codes;
  - two identical runs are bit-identical;
  - the solver never increases the fit objective;
  - under force-reject, the cache is bit-identical to static_calib, and every rejected instance's codes are
    bit-identical to static_calib codes;
  - future perturbation (Q/K/V after the seal of block 3) changes no code or acceptance of blocks <= 3 (max diff 0)
    for every corrected arm;
  - probe_max <= seal for all blocks;
  - pack/unpack parity 0;
  - payload bytes are identical across arms.
- G2.2 oracle (A-T11): on tiny exhaustive problems (B=4, dv=2, 3^8 configurations, budgets {2,4,8}, lam in {0, 0.01}):
  - mean captured fraction (J0 - Jgreedy)/(J0 - Jopt) >= 0.70 (problems with J0 - Jopt <= 1e-12 are excluded);
  - greedy is legal and within budget 100% of the time.
- G2.3 nontrivial feasible region beyond static_calib (A-T09), both of:
  - (a) Pooled over all 96 A-T09 docs, csgc vs the strongest control on `nmse_proj` gives a point gain >= 5% and a
    one-sided 95% LCB > 0.
  - (b) No negative-cross-only cherry-picking. Instances are (doc, layer, kv-head). They are stratified by
    PRE-TREATMENT fit-row cross ratio rho = cross/(ek+ev). This uses the base codes on FIT probes only, summed over
    blocks, and is recorded by the csgc run before any decision:
    - neg: rho < -0.05;
    - zero: |rho| <= 0.05;
    - pos: rho > 0.05.
    In every stratum with n >= 20 instances, test head-local NMSE of csgc vs whichever of {static_calib, sc_separate} has
    the lower stratum mean, using a doc-cluster bootstrap. The criterion holds if at least 2 such strata exist
    and at least 2 strata have a Holm-adjusted one-sided p (= bootstrap P(gain <= 0)) < 0.05.
- G2.4 controlled false acceptance (A-T12):
  - Per accepted (instance, block), harmful = the per-block held-out objective on future rows (positions
    s_b+4..s_b+R, stride 4; evaluation only) is worse than base.
  - Harmful-accept fraction <= 0.25 in both the pooled A-T09 default and the shift setting.
- G2.5 stability (A-T10 and shift):
  - In every A-T10 cell and in the shift setting, mean nmse_proj gain of csgc vs static_calib >= -1%.
  - No accepted move has |dz| > 1.
  - Solver rounds <= max_rounds.

Failure handling:
- If G2.1 fails because of a code bug, it is fixed, documented and re-run with thresholds unchanged.
- If G2.2, G2.3, G2.4 or G2.5 fails, A-G2 FAILs. This kills Branch A before any GPU work.

### A-G3 (A2-01, Qwen2.5-0.5B, screen only; plan A-T16)
PASS iff all of the following hold on the 8 held-out docs:
- point gain >= 5% vs the strongest same-byte control on nmse_proj;
- >= 6/8 (>= 75%) held-out docs have a positive per-doc gain vs that control;
- mean NLL of csgc <= 1.01 x static_calib on held-out C4 and on WikiText-2 (each set separately);
- exact bytes: identical payload across arms and pack parity 0;
- zero leakage:
  - probe_max <= seal;
  - future-perturbation diff 0;
  - doc overlap with old AKV 0;
  - frozen ids reproduced.

Additional rules:
- Batch-size invariance check: bs=1 vs the chosen bs on 2 docs. The code mismatch fraction must be <= 1e-4 and the
  relative |dNLL| <= 1e-4. Otherwise the job is INVALID and re-runs at bs=1. That is not a FAIL.
- No 95% confirmatory claim is made from 8 docs. No parameter sweep is run to rescue a failure.

### A-G4..A-G6
These are the plan's gates, verbatim.
- A-G4 (1.5B):
  - >= 5% gain;
  - one-sided 95% paired-bootstrap LCB > 0;
  - all 3 seeds positive;
  - PPL/NLL within 1%;
  - exact bytes;
  - zero future leakage.
- A-G5 (Llama-3.2-3B):
  - positive held-out LCB;
  - quality non-inferiority;
  - all invariants hold.
- A-G6: large-scale benefit survives and is measured honestly.

Each later gate needs a PREREG addendum, written before its run, with fresh doc lists.

## 7. Kill conditions (Branch A stops)
Branch A stops on any of the following:
- static_calib (or sc_separate) remains stronger;
- held-out LCB <= 0 at a confirmatory gate;
- fit-only gain (the val/held-out gain vanishes);
- any future leakage;
- bytes differ;
- PPL/NLL regression > 1%;
- novelty NO-GO;
- a failure of A-G2.

## 8. Multiplicity
- There is one primary contrast per gate: csgc vs the strongest control on nmse_proj.
- The A-G2(b) strata use Holm across the 3 strata.
- All other metrics are descriptive.
- Seeds, docs and the strongest-control rule are fixed above.

## 9. Budgets
- A1-01: local CPU, <= 2 h wall.
- A2-01: 1 GPU job (RTX PRO 6000), est. 0.5–1.0 h including load. The cap is 3 h. It does not run unless A-G2 PASSes.
