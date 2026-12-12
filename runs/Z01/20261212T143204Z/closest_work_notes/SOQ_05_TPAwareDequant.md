# SOQ_05_TPAwareDequant

**Track:** SOQ

**Citation:** A. Hoque, M. Srivatsa, C.-C. Yang, R. Ganti. TP-Aware Dequantization. arXiv:2402.04925, Jan 2024.

**URL / id:** https://arxiv.org/abs/2402.04925

**What was actually read:** Full text PDF (s1-s2, Algorithms 1-3).

## Mechanism (equation level)
GPTQ act-order yields g_idx_actorder[i] = floor(phi(i)/G); argsort gives P making groups contiguous (ExLlamaV2 trick). TP-aware algorithm permutes the columns of W1 (up) by P2 so that Y1 arrives already ordered for W2 (down) -> no AllGather and no reorder of Y1; P1 (input of W1) remains an online gather.

## Overlap with our track
PARTIAL: demonstrates the exact absorption of a down_proj input permutation into the producer (MLP hidden-permutation symmetry) in deployment. The permutation is GPTQ's act-order, not optimised for group error.

## Required comparison / consequence
GPTQ act-order (with g_idx), static_groups, and act-order-absorbed (this trick) are mandatory SOQ baselines.
