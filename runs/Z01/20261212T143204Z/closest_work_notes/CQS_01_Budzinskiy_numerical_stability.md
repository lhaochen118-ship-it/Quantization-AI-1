# CQS_01_Budzinskiy_numerical_stability

**Track:** CQS

**Citation:** S. Budzinskiy, W. Fang, L. Zeng, P. Petersen. Numerical stability analysis of large language models. arXiv:2503.10251 (v. 2026 revision).

**URL / id:** https://arxiv.org/abs/2503.10251

**What was actually read:** Full text PDF: s1 (contributions), s2 (Model 2.5 GEMM with quantisation precision u_q and accumulation u_a; precisions u_w<=u_a<=u_r<<u_q), s3 statements of Thms 3.1-3.3 (RMSNorm/LayerNorm condition numbers and FP error), s4 statements (FF/SwiGLU error), s5/s6 headlines (softmax, attention local Lipschitz), s7 headline. Proofs not checked.

## Mechanism (equation level)
Deterministic mixed-precision rounding-error analysis: |fl(Y+WX)-(Y+WX)| <= u_a|Y| + (gamma_MM(d,u_a)+gamma(2,u_q)+...)|W||X| (Model 2.5); normwise condition numbers of RN(x)=g*x/sqrt(||x||^2/d+eps) and LN; SwiGLU block error ~ (4u_w+29u_q+94 gamma_MM)|W_gate||x| * |W_up||x| + O(u_q^2); softmax error with attention sinks; sequence-length-independent local Lipschitz bounds for self-attention; whole-transformer forward error governed by weight magnitudes and residual-stream growth.

## Overlap with our track
PARTIAL (closest): covers the same component list as CQS (linear, residual composition, RMSNorm, softmax attention). Differences CQS must keep: (1) CQS bound is non-asymptotic/sound (no dropped O(u^2) terms, no '<~'); (2) uses the candidate's actual DeltaW = W_q - W (group-wise, possibly non-uniform) rather than a uniform relative rounding model u_q; (3) explicit certified input domain incl. RMSNorm denominator lower bound and bounded attention logits; (4) used as an a-posteriori admissibility filter on quantization candidates.

## Required comparison / consequence
CQS's C02 must report bound/true-error ratio side by side with a Budzinskiy-style first-order estimate; if CQS is not tighter or not sound where the first-order one fails, CQS has no contribution beyond this paper.
