# KCQ_06_TC02_exclusions_SRR_LCQAT_MixNLQ_Beyond4

**Track:** KCQ (TC-Z01-02 exclusion boundary)

**Citation:** SRR (Cho et al., arXiv:2602.02001, ICML 2026); LC-QAT (Wang et al., arXiv:2606.10531, ICML 2026); MixNLQ (NeurIPS 2026 poster 153190); Beyond 4 bits (Sukthanker et al., arXiv:2610.28537).

**URL / id:** https://arxiv.org/abs/2602.02001 ; https://arxiv.org/abs/2606.10531 ; https://neurips.cc/virtual/2026/poster/153190 ; https://arxiv.org/abs/2610.28537

**What was actually read:** SRR, LC-QAT, Beyond-4-bits: arXiv abstracts read. MixNLQ: UNREAD (neurips.cc blocked by session network policy; no arXiv/OpenReview copy found; only a search-engine excerpt of the abstract was seen). Name resolution: 'Beyond-4-bit recovery' in the plan is mapped to arXiv:2610.28537 (closest title match; the plan does not cite an id).

## Mechanism (equation level)
- SRR: W ~= Q + L R; preserve top-k singular subspace of activation-scaled W, quantize residual, spend r-k rank on error reconstruction (rank-allocation criterion).
- LC-QAT: 2-bit weight-only VQ-QAT; quantized weights = learned affine map over discrete vectors; lookup-free differentiable training.
- MixNLQ (excerpt only): non-linear (linear+exponential) quantization grid for heavy tails.
- Beyond 4 bits: data-centric 2-bit study; VQ codebook + task-aligned calibration + codebook-only distillation recovery.

## Overlap with our track
NONE with KCQ by construction. Exclusion boundary: KCQ does not add low-rank branches (SRR), does not use VQ/codebooks or QAT (LC-QAT, Beyond-4-bits), does not change the quantization grid to a non-linear mapping (MixNLQ) unless that mapping *is* the native kernel's contract, and does not do recovery fine-tuning. KCQ only changes codes/scales inside a fixed native format and evaluates them through that format's exact arithmetic.

## Required comparison / consequence
None; cite as excluded families.
