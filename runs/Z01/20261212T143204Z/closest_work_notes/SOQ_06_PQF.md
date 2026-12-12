# SOQ_06_PQF

**Track:** SOQ

**Citation:** J. Martinez et al. Permute, Quantize, and Fine-tune: Efficient Compression of Neural Networks. CVPR 2021; arXiv:2010.15703.

**URL / id:** https://arxiv.org/abs/2010.15703

**What was actually read:** Abstract only (plus the description in survey arXiv:2608.25188 s6.2). Full text NOT read.

## Mechanism (equation level)
Adjacent-layer permutations preserve function; search permutations that make weight sub-vectors easier to vector-quantize (rate-distortion criterion; per survey: minimise determinant of sub-vector covariance), then annealed VQ and fine-tuning.

## Overlap with our track
PARTIAL (conceptual ancestor): 'choose an exact permutation to change grouping for compression' predates SOQ by 5 years. Differences: VQ codebooks in CNNs vs scalar group-wise LLM formats.

## Required comparison / consequence
Cite; no experimental comparison required.
