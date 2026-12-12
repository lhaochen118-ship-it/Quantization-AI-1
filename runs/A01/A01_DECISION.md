# A01 gate A1 — decision record

- Run 1 (`20261212T143754Z`, HF-native Qwen2RMSNorm): **FAIL** on TC-A01-04 only. Residual-stream permutation gave max |dlogit| = 2.5e-5
  against a preregistered float64 tolerance of 1e-8 (the logits themselves reach about 30 in absolute value). All other
  valid transforms were exactly 0, and every invalid control broke the function (>9).
- Cause identified: HF `Qwen2RMSNorm` casts its input to float32 internally, so in a float64 model the variance sum
  is computed in float32. Permuting the residual dimensions changes the summation order, which changes the rounding.
- Diagnostic run 2 (`20261212T143907Z`, RMSNorm computed in float64, declared after run 1 with a stated hypothesis): **PASS**.
  Residual permutation reaches 2.3e-13 and the composition of all symmetries 9.3e-14; every control still breaks.
- **Decision: A1 PASS.** Every symmetry is mathematically exact on the real Qwen2.5-0.5B graph (GQA, RoPE, RMSNorm,
  q/k/v bias, tied embeddings).
- Caveat carried forward: in the shipped float32-norm implementation, S-RES is exact only up to float32 rounding
  (about 1e-6 relative). It is not bit-identical. Any SOQ claim must state this.
- Descriptive signal for A02, not evidence: sorting down_proj columns by norm lowers RTN W4 g128 weight error by
  3–7% on real layers. Random permutations change it by less than 0.3%. The q_proj per-layer sort cannot be
  realised, because S-RES is one global permutation shared by all layers.
