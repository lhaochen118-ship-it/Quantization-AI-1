# CCIPQ research state (2026-12-13)

PREREG: threshold_version ccipq-prereg-v1. Frozen v1 sha de4b1a2c…2352; v1.1 addendum (P<->X pairing fix, M instrument
v1.1, thresholds unchanged, NEEDS_REVIEW) sha 8cdafad4…66f4. History: state/evidence/PREREG_hash_history.txt.

## C-G0 (C0-01 novelty audit): NEEDS_REVIEW, proposed PASS, verdict NARROWED
Closest prior art: InfoQ (arXiv 2508.04753; pooled info-guided bit allocation), FidelityQ (2610.14934), PRISM
(Discover Computing 29:700, doi 10.1007/s10791-026-10580-5; snippets only, full text unavailable), FAMPWQ (2608.24945),
"Accuracy is Not Enough" (2609.07664), fairness-aware quantization (2602.23192, 2605.17160).
Remaining claim: source-stratified (parametric/context/conflict/multi-hop) cross-fitted info-loss estimator with
calibrated intervals plus minimax-over-sources allocation at a fixed byte budget. Risk: this is close to group-DRO over
sources; PRISM overlap not fully verifiable. Record: results/ccipq-c0-01/out/, state/evidence/C0-01.json.

## C-G1 (C0-02 benchmark + estimator spec)
- v1 (results_superseded/ccipq-c0-02-v1): FAIL, kept. P/X eligibility was 0 because of a bug (P<->X pairs span strata).
  M v1 was really at chance (acc 0.281, Wilson LB 0.213).
- r1 (results/ccipq-c0-02-r1, PREREG v1.1, 2236 s CPU): PASS. Zero split overlaps; CF parquet sha e271168e…dc64b.
  lambda: onehot 1e-2, ord 1e-3, pair 1e-2 (same as v1). Dev worlds: lower-bound property 12/12, median rho 0.963.
  Qwen2.5-0.5B-Instruct measurability (acc / Wilson LB): P 0.688/0.570, X 1.000/0.947, C 0.948/0.897,
  M 0.740/0.660. Projected eligible calib pairs: P+X 8352, C 3840, M 2475 (>=1024 each).
- Order of runs: C1-01 ran on the v1 lambda selection, which r1 reproduced exactly.

## C-G2 (C1-01, 36 held-out synthetic worlds, 1243 s CPU): FAIL
- PASS: median Spearman rho (n=2048) 0.939 [0.929, 0.950] (n=512 0.804, n=128 0.340); unseen templates 0.923;
  permutation null frac(lo>0) 0.00, mean -0.015; distinguishability margins 0.427/0.483 vs pooled info/KL;
  decision: disjoint median W_pooled - W_minimax 0.192, median W_c - W_u3 -0.171, regret c 0.000 vs pooled 0.065.
- FAIL: 90% CI coverage of exact D (gamma=0, n=2048) 0.13 (needs >=0.80). D_hat is below exact in 98.6% of cells;
  mean bias -0.090 nats; median CI half-width 0.012. The intervals are far too narrow for a biased estimate.
- FAIL: false-safe rate under source shift 0.085 (needs <=0.05). In-distribution rate 0.017 passes.
- Kill condition "estimator uncalibrated" applies. Branch C stops before any GPU work.

## C2-01 preparation (not launched)
Code: code/ccipq/pilot.py + quant.py, CPU smoke tests pass (13 tests). CPU check against the official checkpoints
(Qwen2.5-0.5B-Instruct, WikiText-2 test, 40x512 windows):
fp 18.10; RTN-W4 24.01; official GPTQ-Int4 21.37; ours 20.36 (-4.7%, within 5%);
official AWQ 21.84; ours 20.49 (-6.2%: outside the 5% band, ours is better); RTN-W3 75.48; our GPTQ-W3 33.13
(sane, unlike the CDQ GPTQ result of 376). Raw numbers: results/ccipq-c2-prevalidation-cpu/validation_cpu.json, 2716 s.
Likely cause: our calibration is WikiText-2 train, i.e. in-domain. Under the C-G3 rule this would make an AWQ arm
INVALID. Needs review before any GPU run: either calibrate on C4 as the GPU job does, or have the owner rule on it.
New asset qtri-asset-ccipq (CounterFact parquet + the two official checkpoints); about 1.5 GPU-h.

## FINAL STATE (2026-12-13): CLOSED — NO-GO by owner; PREREG v1.1 rejected. See ../REPORT_NEGATIVE.md.
