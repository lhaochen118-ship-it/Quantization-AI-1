# CCIPQ (V0.4 Branch C) — NEGATIVE / CLOSED (owner decision 2026-12-13 ~08:15Z)

**Decision:** Branch C closed as NO-GO. PREREG v1.1 addendum REJECTED.

## Gate record (frozen PREREG ccipq-prereg-v1)
| Node | Gate | Status | Basis |
|---|---|---|---|
| C0_01 | C-G0 novelty | NOT_APPLICABLE | branch closed before owner review; audit in `results/ccipq-c0-01/out/`, `state/evidence/C0-01.json` |
| C0_02 | C-G1 benchmark+spec | **FAIL** | v1 run FAIL stands (`results_superseded/`, `state/evidence/C0-02_v1_superseded.json`): recall/context pairing bug + multi-hop at chance (0.281). The r1 re-run under v1.1 is NOT accepted because v1.1 was a post-FAIL prereg change. |
| C1_01 | C-G2 synthetic | **FAIL** | coverage 0.13 (≥0.80 needed), shift false-safe 0.085 (≤0.05); see `state/audit_C1_01.md` |
| C2_01…C5_01 | — | NOT_APPLICABLE | closed; no GPU spent |

## What was learned (keep for future work)
- Plug-in source-wise information-loss estimator: systematic downward bias of about 0.09 nats, against a CI half-width of about 0.012. Variance-only intervals cannot be calibrated.
- Rank quality depends strongly on sample size: median ρ is 0.34 at n128, 0.80 at n512, about 0.94 at n2048, and 0.63 under source shift.
- Minimax-by-source allocation beat pooled allocation on worst-source loss (median 0.192) in disjoint worlds. Without shift the gain was 0.
- Quantizer reproductions on Qwen2.5-0.5B-Instruct, WikiText-2:

  | Arm | Ours | Official | Note |
  |---|---|---|---|
  | GPTQ W4 | 20.36 | 21.37 | within 5% |
  | AWQ W4 | 20.49 | 21.84 | −6.2%, outside the band; WikiText-2 train calibration, same domain as test |
  | GPTQ W3 | 33.1 | — | the CDQ E09_L PPL of 376 is specific to that reimplementation |

- Ops: OMP/OPENBLAS/MKL threads = 1 when agents share CPU (lesson Q20). Report the full sample-size and shift range, not the best-n headline (lesson R6).

Code, results and evidence are kept unchanged for audit. No GPU hours were used.
