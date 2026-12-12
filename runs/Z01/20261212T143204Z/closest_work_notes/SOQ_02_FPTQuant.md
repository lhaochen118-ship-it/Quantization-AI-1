# SOQ_02_FPTQuant

**Track:** SOQ

**Citation:** B. van Breugel, Y. Bondarenko, P. Whatmough, M. Nagel. FPTQuant: Function-Preserving Transforms for LLM Quantization. arXiv:2506.04985 (Jun 2025); ICML 2026, PMLR 306.

**URL / id:** https://arxiv.org/abs/2506.04985

**What was actually read:** Full text PDF: Sections 1-3 (related work, FPT design principles P1-P3, s3.1.1-3.1.3 incl. Theorem 3.1); experiment section skimmed. Appendix C proof not checked. Official code not inspected.

## Mechanism (equation level)
- T_k / T_k-bar: pre-RoPE, block-diagonal of scaled 2x2 rotations, one per RoPE frequency pair: T_k = diag(s) diag({R_n}), T_k-bar = diag(s^-1) diag({R_n}); <f(x_i Wq T_k-bar, i), f(x_j Wk T_k, j)> = <f(x_i Wq, i), f(x_j Wk, j)> (Thm 3.1); per KV head, repeated across the m query heads of a GQA group.
- T_v: arbitrary invertible matrix per value head merged into W_v and (inverse) into W_o; GQA-consistent.
- T_u: per-channel scaler merged into up and down projections; T_r: residual rotation merged into all linears (SpinQuant R1); T_d: (partly online) Hadamard; pseudo-dynamic residual scaling S_n (cheap online).
- Objective: local Lp-norm of merged quantities, then end-to-end training so quantized outputs match FP.

## Overlap with our track
PARTIAL but strong on the attention side: SOQ's within-V-head permutations are a special case of T_v; any RoPE-pair-preserving operation on Q/K is a special case of T_k (block 2x2 orthogonal per pair); residual permutations are a special case of T_r. FPTQuant does NOT use MLP hidden permutations and does not optimise group assignment of weight-only group formats (its target is W4A4/static INT4 activation outliers).

## Required comparison / consequence
Compare SOQ against FPTQuant mergeable transforms on the same model/format (or document why not reproducible); SOQ may not claim attention-side transform classes as novel.
