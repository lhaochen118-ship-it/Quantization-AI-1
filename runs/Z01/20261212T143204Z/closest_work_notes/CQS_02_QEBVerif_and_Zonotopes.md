# CQS_02_QEBVerif_and_Zonotopes

**Track:** CQS

**Citation:** Y. Zhang, F. Song, J. Sun. QEBVerif: Quantization Error Bound Verification of Neural Networks. CAV 2023, arXiv:2212.02781; R. Debbas, E. Goubault, S. Putot. Zonotopic Analysis of Quantization Error in Neural Networks. arXiv:2611.24648 (Nov 2026).

**URL / id:** https://arxiv.org/abs/2212.02781 ; https://arxiv.org/abs/2611.24648

**What was actually read:** Abstracts only.

## Mechanism (equation level)
QEBVerif: differential reachability analysis propagates intervals on the *difference* between DNN and QNN layer by layer, MILP fallback -> sound & complete for ReLU FFNs with quantized weights and activations. Zonotopes: unified round-clamp abstract transformer, constrained zonotopes; 70-85% tighter than QEBVerif's DRA at small radii; ReLU FFNs (ACAS Xu).

## Overlap with our track
PARTIAL: sound differential quantization-error certification is established; neither handles attention/softmax/RMSNorm/residual transformer blocks nor LLM scale.

## Required comparison / consequence
On a toy ReLU block, CQS's linear/residual terms should not be looser than DRA; cite both.
