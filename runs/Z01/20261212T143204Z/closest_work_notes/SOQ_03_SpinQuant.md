# SOQ_03_SpinQuant

**Track:** SOQ

**Citation:** Z. Liu et al. SpinQuant: LLM quantization with learned rotations. arXiv:2405.16406; ICLR 2025.

**URL / id:** https://arxiv.org/abs/2405.16406

**What was actually read:** Full text PDF, targeted reading of s3 (rotation parameterisation R1-R4, Cayley optimisation) and weight-only appendix table; rest skimmed. Code not inspected.

## Mechanism (equation level)
R1 (residual stream, absorbed after folding RMSNorm gain), R2 (per-head, W_v/W_o, absorbed), R3/R4 online Hadamard (KV, down_proj input). R1,R2 learned on the Stiefel manifold with Cayley SGD to minimise the quantized network's loss.

## Overlap with our track
PARTIAL: permutation matrices are orthogonal, so SOQ's residual and V-head permutations lie inside SpinQuant's (R1,R2) search set; SpinQuant never restricts to permutations nor optimises group boundaries. Permutations differ in being exact under FP weight storage (pure re-indexing, no re-rounding of merged FP16 weights) and not requiring RMSNorm-gain folding.

## Required comparison / consequence
SOQ must be evaluated (a) vs SpinQuant/QuaRot and (b) as an add-on after them; if gains vanish after rotation, SOQ value is limited to non-rotated deployments.
