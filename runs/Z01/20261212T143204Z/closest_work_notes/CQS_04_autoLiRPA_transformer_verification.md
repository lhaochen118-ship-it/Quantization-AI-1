# CQS_04_autoLiRPA_transformer_verification

**Track:** CQS

**Citation:** K. Xu et al. Automatic Perturbation Analysis for Scalable Certified Robustness and Beyond (auto_LiRPA), NeurIPS 2020, arXiv:2002.12920; Z. Shi et al. Robustness Verification for Transformers, ICLR 2020, arXiv:2002.06622.

**URL / id:** https://arxiv.org/abs/2002.12920 ; https://arxiv.org/abs/2002.06622

**What was actually read:** Abstracts only.

## Mechanism (equation level)
LiRPA/CROWN linear relaxations propagated over arbitrary computational graphs incl. self-attention (Shi et al. handle cross-nonlinearity and cross-position dependency).

## Overlap with our track
PARTIAL with an UNRESOLVED equivalence risk: building the graph g(x) = f_q(x) - f(x) (both networks share the input) and bounding ||g|| over an input box with auto_LiRPA is a generic sound differential certificate for exactly CQS's question. If it is tractable and tighter, CQS's compositional closed form is only a cheaper approximation.

## Required comparison / consequence
Mandatory comparison in C02 on at least one block: CQS bound vs auto_LiRPA (CROWN/IBP) bound on the difference graph, same domain; report tightness and cost.
