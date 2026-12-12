# L03 seed-17 run on Kaggle RTX PRO 6000 — gate L-AKV-1: BLOCKED (preflight P1)

- Shard: ctx 2048, seed 17, arms C1,C2,C3,M,O, 48 windows, causality audit 11520 records / 0 violations, P2 (bytes) PASS.
- P1 (frozen tol max|dlogit| <= 1e-2, fp16) FAILED on all 48 sequences: max |dlogit| vs full forward 0.050–0.098.
  The prefix-cached path is bit-identical to the model's own KV cache (diff 0.0, captured K/V == model cache), so the
  gap is fp16 kernel/shape-dependent rounding between a full-sequence forward and prefix+suffix evaluation on this GPU,
  not a harness bug in the K/V path.
- Hardware deviation: the spec names Kaggle T4 (fp16). T4 kernels stay QUEUED for hours on these accounts
  (kinh_nghiem QR-A04), so the run used RTX PRO 6000 (sm120). Recorded, not hidden.
- Per the preregistration, a failed preflight makes the gate BLOCKED (never FAIL); no outcome statistics are claimed.
- Not done (needs owner decision): any change of the P1 tolerance would be an L01-SPEC-1.1 amendment made after
  seeing arm-level KL numbers in the log, i.e. post hoc. Alternatives: run on T4 if a T4 slot ever starts, or
  amend P1 to an fp32 full-forward comparison (pre-declared before re-running), then re-run seed 17.
