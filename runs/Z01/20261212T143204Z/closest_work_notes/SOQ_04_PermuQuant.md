# SOQ_04_PermuQuant

**Track:** SOQ

**Citation:** Y. Cheng et al. PermuQuant: Lowering Per-Group Quantization Error by Reordering Channels for Diffusion Models. arXiv:2605.09503, May 2026.

**URL / id:** https://arxiv.org/abs/2605.09503

**What was actually read:** Full text PDF: abstract, s1, s3 (problem statement and second-moment criterion). Experiments skimmed. Code not available.

## Mechanism (equation level)
Per-group quantization error depends on channel order pi through contiguous groups {G_k(pi)}; channels sorted by joint activation/weight second moment so similar-range channels share a group; calibration-based acceptance (apply only if error decreases); accepted permutations folded into adjacent modules offline (no runtime permutation). W4A4 NVFP4 on DiT/FLUX.

## Overlap with our track
PARTIAL-STRONG: same lever and same 'absorb into adjacent modules' deployment claim; different domain (DiT, W4A4), heuristic sort not a coupled-orbit objective, no GQA/RoPE/gated-MLP treatment.

## Required comparison / consequence
Include a PermuQuant-style second-moment sort (with acceptance rule) as a cheap SOQ baseline.
