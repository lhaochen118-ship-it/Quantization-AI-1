# L04 (REQ) on Kaggle RTX PRO 6000 — gate L-REQ-1: BLOCKED (preflights P1, P3)

- Stages run: prepare (splits OK, all disjointness checks pass), preflight. Stopped at preflight per L01-SPEC-1.0.
- P1 (hooked fp16 MoE block output == module output, rel <= 1e-3; routes identical except ties): teacher layer 1
  rel err 1.032e-3 (> 1e-3, marginal); 0 non-tie route mismatches anywhere. P-fp16 and P2 passed.
- P3 (peak memory <= 14 GB per GPU): 15.40 GB reserved on the single RTX GPU. The limit was written for Kaggle T4 x2
  (16 GB each, model split across two GPUs); on one 95 GB GPU the whole model sits on cuda:0.
- Both failures are hardware-bound validity checks of a T4-specified protocol, not evidence about REQ. No outcome
  statistic was computed. T4 sessions on these accounts stay QUEUED for hours (kinh_nghiem QR-A04).
- Not done (owner decision): re-specifying P1/P3 for RTX would be an L01-SPEC-1.1 amendment.
