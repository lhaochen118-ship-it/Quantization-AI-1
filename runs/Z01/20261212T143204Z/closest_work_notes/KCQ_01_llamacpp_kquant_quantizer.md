# KCQ_01_llamacpp_kquant_quantizer

**Track:** KCQ

**Citation:** ggml-org/llama.cpp, ggml/src/ggml-quants.c (make_qx_quants, make_qkx2_quants, quantize_row_q4_K_ref/_impl) and ggml/src/ggml-cpu/ggml-cpu.c (type_traits_cpu). Fetched from master on 2026-12-12 (commit not pinned; raw.githubusercontent).

**URL / id:** https://github.com/ggml-org/llama.cpp

**What was actually read:** Source code read: make_qkx2_quants (lines ~808-870), quantize_row_q4_K_ref (~1467-1530), Q4_K type traits in ggml-cpu.c (~320).

## Mechanism (equation level)
Q4_K: super-block of 256 = 8 sub-blocks of 32. Per sub-block: weights w_l = rms(x)+|x_l| (or imatrix), weighted LS fit of (scale,min) over nstep=20 candidate inverse scales iscale=(rmin+rdelta*is+nmax)/(max-min), L=clamp(round(iscale*(x-min)),0,15); then sub-scales and mins quantized to 6 bits against fp16 d=max_scale/63, dmin=max_min/63, and codes recomputed as l=clamp(round((x+dm)/d),0,15) using the *quantized* scales. Dot product: vec_dot_type = Q8_K, i.e. activations are requantized to 8-bit blocks and the dot product is ggml_vec_dot_q4_K_q8_K.

## Overlap with our track
PARTIAL: the native quantizer is already storage-contract-exact (6-bit sub-scales, fp16 super-scales, code re-derivation) -> 'optimise codes/scales under exact native storage format' is NOT novel. It does not model the activation-side contract (Q8_K requantization) nor accumulation order in its objective.

## Required comparison / consequence
KCQ's primary storage-side baseline for GGUF backends is llama.cpp's own quantizer with imatrix; KCQ novelty must come from the dot-product/epilogue part of the contract.
