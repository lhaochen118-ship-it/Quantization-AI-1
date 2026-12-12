# SOQ_01_InvarExplore

**Track:** SOQ

**Citation:** Y. Wen, Y. Cao, L. Mou. Exploring Model Invariance with Discrete Search for Ultra-Low-Bit Quantization (InvarExplore). arXiv:2502.06844, Feb 2025.

**URL / id:** https://arxiv.org/abs/2502.06844 ; PDF https://arxiv.org/pdf/2502.06844

**What was actually read:** Full text PDF (pdftotext): Sections 1-4 incl. Eqs (1)-(23), Algorithm 1, Tables 1-2. Appendix skimmed only. Code not inspected.

## Mechanism (equation level)
- Quantizer: asymmetric INT group quantization over *contiguous memory* groups (g=128): q = round(W_g/s_g)+z_g, s_g=(max-min)/(qmax-qmin) (Eqs 1-4).
- Search space restricted to FFN z = W_down f(W_up x + b_up) + b_down (Eq 7, OPT/ReLU):
  - permutation: W_up' = P W_up, b_up' = P b_up, W_down' = W_down P^T (Eqs 8-11) -- exact;
  - scaling S=diag(s): exact only for positively homogeneous f (ReLU) (Eqs 12-15);
  - 2x2 pair rotations: *approximate* invariance (Eqs 16-20).
- Objective: L = CE(X, quant(theta)) + alpha*MSE(H, H0) on a tiny calibration set (Eq 23).
- Search: hill climbing; per step pick a layer, reshuffle ~10% of its neurons, random-walk scales/angles; accept iff loss decreases (Alg. 1). Applied as add-on after GPTQ/AWQ/OmniQuant; 2-bit g128 OPT-1.3B..13B. Ablation: permutation alone improves AWQ 13B WikiText2 PPL 35.89 -> 29.95.

## Overlap with our track
EQUIVALENT to SOQ's core MLP mechanism: an exact hidden-channel permutation, absorbed into weights (no metadata, no inference op), chosen because it changes which weights of W_down share a group scale, scored by quantized-model loss. SOQ cannot claim 'searching exact permutations to reduce group-quantization error' as novel.
Not covered by InvarExplore: gated MLP (trivial extension: permute gate and up rows jointly), residual-stream permutation through RMSNorm (gain permuted), within-V-head permutations for o_proj, GQA constraints, any group-boundary-aware (non-random) objective, and interaction with rotations (QuaRot/SpinQuant).

## Required comparison / consequence
Reimplement InvarExplore permutation-only search on the target gated/GQA model at equal compute as SOQ's primary baseline; SOQ must beat it or be NO-GO.
