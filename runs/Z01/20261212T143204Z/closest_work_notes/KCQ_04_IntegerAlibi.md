# KCQ_04_IntegerAlibi

**Track:** KCQ

**Citation:** T.-R. Chen. The Integer Alibi: Localizing Cross-Kernel Divergence in INT8-Quantized LLM Inference. arXiv:2608.13756, Aug 2026.

**URL / id:** https://arxiv.org/abs/2608.13756

**What was actually read:** Abstract only.

## Mechanism (equation level)
Swap CUTLASS vs Triton scaled-INT8 GEMM in vLLM with everything else fixed: each arm bit-reproducible, arms never agree end-to-end; with identical operands INT32 accumulation is exact (no overflow bound verified), differences <=1 bf16 spacing localised to scale application and output rounding; flips concentrate at small logit margins (ROC-AUC 0.94).

## Overlap with our track
PARTIAL (evidence, not a quantizer). It (i) shows contract fields after the accumulator matter for outputs, and (ii) bounds their size at ~1 ulp for INT8 GPU kernels, which is a strong prior that fake-vs-native *ranking reversals* may be rare.

## Required comparison / consequence
KCQ's B02 must pre-register the expected discrepancy magnitude using this kind of localisation; a null result -> KCQ NO-GO (engineering only).
