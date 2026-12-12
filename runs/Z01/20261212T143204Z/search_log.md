# Z01 search log (2026-12-12 UTC)

Tools: WebSearch (standard/extended), curl to arxiv.org/abs, arxiv.org/pdf (pdftotext), raw.githubusercontent.com, proceedings.mlr.press.
export.arxiv.org API returned "Rate exceeded" on the first batched query, so abstracts were taken from arxiv.org/abs pages (citation_* meta tags).
Blocked by session network policy: neurips.cc, aclanthology.org. GitHub REST API: repository access not enabled (raw files still readable).
All retrieved files are hashed in sources_retrieved.csv (includes items used later by Z04).

Queries (WebSearch):
1. FPTQuant function-preserving transforms LLM quantization arXiv
2. channel permutation group-wise weight quantization LLM reduce group quantization error arXiv 2025 (extended)
3. SRR low-bit LLM quantization arXiv 2025 residual reconstruction "SRR"
4. MixNLQ nonlinear quantization LLM ; "MixNLQ" post-training nonlinear low-bit quantization ... openreview OR arxiv
5. LC-QAT quantization-aware training LLM low-bit
6. DRQ quantization large language models low-bit 2026
7. "Beyond 4-bit" OR "beyond-4-bit" recovery quantized LLM accuracy recovery
8. DPQ post-training quantization target-aware calibration LLM uncertainty
9. permutation invariance hidden neurons reorder to improve group quantization LLM function-preserving permutation search (extended)
10. arXiv 2026 "channel permutation" "group quantization" weight-only LLM absorbed no overhead (extended)
11. exact symmetry parameter space quantization attention head permutation GQA quantization error search
12. fake quantization vs real integer kernel mismatch bit-exact emulation quantized LLM deployment ranking (extended)
13. certified quantization error bound transformer formal verification quantized LLM output error certificate (extended)
14. quantization optimized under exact kernel arithmetic semantics native format emulator scale rounding accumulator LLM 2026 arXiv (extended)
15. compositional error bound quantization transformer RMSNorm softmax Lipschitz residual propagation provable bound quantized LLM (extended)
16. accumulator-aware quantization A2Q overflow guarantee low-precision accumulation LLM
17. deployment-format-aware rounding optimization GGUF k-quant emulation ... ranking reversal (extended)
18. quantization safety filter sound certificate reject quantized model candidate formal guarantee LLM 2026
19. LLM weight quantization reorder intermediate MLP channels absorbed into up/gate rows down_proj groups act-order without g_idx (extended)
20. simulated quantization does not match deployed kernel numerics ... hardware-faithful post-training quantization LLM 2026 (extended)
21. kernel-faithful quantization rounding optimization FP16 scale storage dequantization order fused epilogue ... "bit-exact"
22. verification of quantized transformer differential verification original vs quantized transformer bound abstract interpretation 2025 2026 (extended)
(Z04 legacy queries 23-25: paired-input/counterfactual PTQ objectives; KV value-codes compensating key error; quantized MoE router calibration / expert substitution.)

Negative results worth recording: no paper found that (a) searches a residual-stream permutation for group-wise weight quantization, (b) optimises codes through a full native dot-product emulator or tests fake-vs-native ranking reversal, (c) composes a sound non-asymptotic quantization-error certificate through RMSNorm + softmax attention + residual blocks of an LLM. Absence of a hit is not proof of absence.
