# B0-01 — FQGQ functional-geometry prior-art and novelty audit (B-T01..B-T04)

Date: 2026-12-13. Auditor: Branch-B agent (clean-room; no other track's method outputs read).
Read depth is stated per item: **ABS** = abstract/landing page only; **FT-x** = targeted full-text extraction of the
method/theory sections (via HTML full text, not every page); **CIT** = known only through a citation in another paper;
**NF** = searched, not found. No paper was read cover-to-cover. Official-code status was taken from the paper or landing
page and was **not** cloned or run in this job.

## 1. Equation / method matrix (B-T01, B-T03)

FQGQ candidate = (a) per-block functional pull-back metric `G = Jᵀ J`, `J = ∂ vec Phi_x / ∂ vec W_b`,
`Phi_x = F_x^{1/2} z_θ(x;W_b)` (Fisher of the model's output distribution at the full-precision point) — i.e. the
Gauss-Newton / Fisher Hessian of the full-model KL w.r.t. one block; (b) matrix-free *low-rank* (not Kronecker)
randomized sketch of G from JVP/VJP products; (c) quotient view: exploit approximate ker(G) when choosing integer codes;
(d) explicit finite-radius curvature control `||ΔPhi|| ≤ ||Jδ|| + (L/2)||δ||²` with L estimated on a trust region and
enforced inside integer code selection; (e) integer-code selection on a fixed grid (same bytes as RTN/GPTQ).

| Work (venue) | Read depth | Metric used for rounding | (a) full-model functional metric | (b) low-rank JVP/VJP sketch | (c) nullspace exploitation | (d) finite-radius curvature control | (e) integer code selection | Official code |
|---|---|---|---|---|---|---|---|---|
| GPTQ–Babai, Chen et al. (ICLR 2026, arXiv 2507.18553) | ABS + slides summary | layer-input Hessian `XXᵀ` (layer-local) | no (layer-local) | no | implicit (input-side lattice) | no (Babai error bound, no-clipping only) | yes (Babai nearest plane = GPTQ) | yes, IST-DASLab/GPTQ-Babai |
| GPTQ / OPTQ (ICLR 2023) | prior knowledge | `XXᵀ` | no | no | implicit input-side | no | yes | yes, IST-DASLab/gptq |
| QuIP / QuIP# (NeurIPS 2023 / ICML 2024) | prior knowledge | `XXᵀ` + incoherence (Hadamard) + E8P lattice codebook | no | no | no | no | yes (LDLQ, = GPTQ) | yes, Cornell-RelaxML/quip-sharp |
| AQLM (ICML 2024) | prior knowledge | layer output MSE (`XXᵀ`), additive codebooks + fine-tuning | no | no | no | no | yes (beam search) | yes, Vahe1994/AQLM |
| QuaRot / SpinQuant (2024) | prior knowledge | rotations for outliers; RTN/GPTQ inside | no | no | no | no | via GPTQ | yes |
| **YAQA — Model-Preserving Adaptive Rounding**, Tseng, Sun, De Sa (ICML 2026, arXiv 2505.22988) | **FT-x** (objective, sketches, rounding, Thm 1) | Hessian of **full-model KL** w.r.t. layer weights (= Fisher/GN pull-back = our G), Kronecker-factored `H ≈ H_O ⊗ H_I` via power iteration / HVPs | **YES** | Kronecker sketch (not low-rank); paper notes HVPs make low-rank approximations possible | no explicit treatment | **no** — bound is on the quadratic model only; no third-order remainder, no trust region | yes (LDLQ generalised with input+output feedback) | "will be released" (status unverified) |
| OAC — Output-adaptive Calibration (AAAI 2025, arXiv 2405.15025) | ABS | output cross-entropy Hessian (Fisher identity, row-wise) in OBS/GPTQ | yes (row-wise approx.) | no | no | no | yes (GPTQ-style) | not checked |
| GuidedQuant (ICML 2025, arXiv 2505.07004) | ABS + slides summary | end-loss gradient-weighted layer output, block-diagonal Fisher per output-channel group | partial (block-diag Fisher) | no | no | no | yes (any layer-wise solver, LNQ) | yes (GitHub per paper) |
| BRECQ (ICLR 2021), AdaRound (ICML 2020) | prior knowledge | 2nd-order Taylor of task loss; block-output (diag) Fisher | partial (block output) | no | no | no (2nd-order only) | yes (learned rounding) | yes |
| SqueezeLLM (ICML 2024) | prior knowledge | diagonal Fisher weighted k-means | diagonal only | no | no | no | non-uniform codebook | yes |
| **RSAVQ** (NeurIPS 2025, arXiv 2510.01240) | **FT-x** (EDSG/WCSG sections) | FIM-induced Riemannian metric (Kronecker `F_O⊗F_I` in appendix); projects VQ error toward low-sensitivity (negative natural-gradient) directions | yes (Fisher of model output) | Kronecker | **yes (error steered to low-sensitivity directions)** | **no** (2nd-order Taylor, explicitly neglects higher order; unit-norm constraint is not a trust region) | codebook update uses Fisher loss; assignment Euclidean | no link found |
| Q2N — Null-space optimisation for PTQ (arXiv 2506.11044; ICLR 2026 submission listed as rejected) | ABS | project quantization error into (approximate) null space of input activations `X` | no (input-side only) | SVD of `XXᵀ` | **yes (input-side nullspace)** | no | plug-in to GPTQ etc. | not checked |
| SQuAT (arXiv 2610.31412, 2026) | ABS | shape-gain spherical E8-derived lattice VQ, QAT | no | no | no | no | yes (exact NN assignment) | not checked |
| Lattice-based VQ for low-bit QAT, Kohli et al. (CPAL 2026, PMLR 328) | CIT only | lattice VQ in QAT | no | no | no | no | yes | unknown |
| GLVQ (NeurIPS 2025), LLVQ Leech lattice (arXiv 2603.11021) | ABS | learned / Leech lattice codebooks | no | no | no | no | yes | not checked |
| FAMPWQ (arXiv 2608.24945; EMNLP 2026 venue **unverified**) | ABS | perturbation-based Fisher layer sensitivity + PPO bit allocation | layer-level scalar only | no | no | no | no (allocation) | not checked |
| OptR — Output-aware rotation for INT2 KV (arXiv 2608.02691) | ABS | post-W_O attention-output error, KV cache | KV, not weights | no | no | no | rotation | not checked |
| WarpQuant | **NF as a paper**; only a model card (Hadamard + output-Fisher sensitivity + block-GPTQ INT3) | output-Fisher column sensitivity | sensitivity only | no | no | no | via GPTQ | model card only |
| Weng et al., certified robustness vs weight perturbations (AAAI 2020) | ABS | certified weight-perturbation region (ReLU nets); robustness-aware quantization | no | no | no | **certificate exists for weight perturbations, but classification-margin, small ReLU nets, not code selection under a functional metric** | partial | not checked |
| Hierarchical end-to-end Taylor bounds (arXiv 2605.10621) | ABS | Hessian + Hessian-Lipschitz cubic remainder certificates | input perturbations only | no | no | yes (input space) | no | not checked |
| Contextual utility of quantization moves (arXiv 2609.09867) | ABS | measured KL of replacement moves; appendix uses Hessian-Lipschitz cubic remainder to compare bounds | measured | no | no | appendix-level remainder bound, not a selection constraint | move selection | not checked |
| Prompt Geometry — pull-back Fisher metrics (arXiv 2611.37472) | search snippet | pull-back Fisher metric for interpretability | yes (prompts, not weights) | no | no | no | no | n/a |

Searches run (2026-12-13, web): GPTQ–Babai; YAQA; null-space PTQ; OAC; GuidedQuant; curvature/trust-region/
certified weight perturbation + quantization; SQuAT; WarpQuant (twice); lattice VQ PMLR 2026; FAMPWQ; pull-back metric +
Jacobian + quantization + nullspace; Fisher projection of quantization error to low-sensitivity directions (extended);
OptR; Hessian-Lipschitz / third-order remainder + rounding; trust-region adaptive rounding + low-rank Fisher sketch.
OpenReview was reached only indirectly (aggregators); repositories were not cloned. This is a **targeted** audit, not
an exhaustive systematic review.

## 2. Exclusion list — NOT claimable as new by FQGQ (B-T02)
1. Lattice / CVP view of GPTQ, Babai nearest-plane rounding, LDLQ, basis reduction (GPTQ–Babai, QuIP).
2. E8/D4/Leech/spherical lattice codebooks, shape-gain VQ (QuIP#, SQuAT, LLVQ, GLVQ, Kohli et al.).
3. Hadamard / rotation incoherence (QuIP#, QuaRot, SpinQuant, OptRot, WarpQuant).
4. Hessian-based rounding (OBS/OBC/GPTQ, AdaRound, BRECQ).
5. Fisher sensitivity, Fisher-weighted objectives, Fisher-based bit allocation (SqueezeLLM, FAMPWQ, WarpQuant, C-PTQ).
6. Output-aware / end-loss-aware quantization, **including the full-model-KL Hessian of a layer = our G** (YAQA, OAC,
   GuidedQuant). The functional pull-back metric `G = Jᵀ F J` of a block is therefore **not** new.
7. Steering quantization error into low-sensitivity / Fisher-low directions (RSAVQ) and into the input-activation null
   space (Q2N). "Exploiting the nullspace" in general is **not** new.
8. Taylor remainder bounds per se (textbook), weight-perturbation certificates in general (Weng et al. 2020), cubic
   remainder bounds as analysis devices (2605.10621, 2609.09867).
9. HVP/JVP-based Hessian access in general (YAQA notes it).

## 3. Candidate-equivalence test (B-T03)
Does "functional quotient metric + finite-radius curvature control + integer-code selection" already exist as one method?
- (a)+(e) **exists** (YAQA: full-model KL Hessian + adaptive rounding; OAC/GuidedQuant partially).
- (a)+(c) **largely exists** (RSAVQ steers error to Fisher-low directions; YAQA's output-side factor H_O captures
  output-side null directions when G is near-Kronecker).
- (d) inside (e): **not found**. No located weight-PTQ method estimates a curvature constant on a trust region and uses
  `||Jδ|| + (L/2)||δ||²` (or any certified remainder) as the objective/constraint of integer code selection, nor reports
  certificate coverage. YAQA's and RSAVQ's analyses are explicitly second-order only.
- (b) low-rank (non-Kronecker) matrix-free sketch of the block pull-back, combined with a layer-local GPTQ metric for the
  unsketched tail: **not found as such**, but it is an incremental engineering variant of YAQA's HVP sketches; on its own
  it is not a defensible contribution.

## 4. Verdict (B-T04): **NARROWED GO** (gate B-G0 = PASS with narrowed claim; coordinator review requested)
Defensible remaining gap (narrow, high obviousness risk):
> Integer-code selection on a fixed grid under the block's full functional pull-back metric **with an explicit,
> estimated finite-radius curvature (trust-region) control and a checkable per-candidate local certificate**, and the
> empirical question whether exploiting functional null directions **beyond what a Kronecker-factored (YAQA-style)
> metric captures** survives that curvature control.

Consequences, binding for all later waves:
1. The contribution must be shown to add value over a **YAQA-style Kronecker-factored full-model-KL metric with the same
   integer solver budget** (added as a mandatory control from Wave 1 on, in addition to RTN/GPTQ/AWQ/QuIP#/AQLM). If
   FQGQ ≈ Kron-G, Branch B reduces to a YAQA restatement → stop.
2. A solver-capacity control (same init + same coordinate-descent budget on the layer-local GPTQ metric) is mandatory,
   because extra search alone can explain gains.
3. The curvature bound is a **local** certificate under an L-smoothness assumption on a stated trust region, with an
   estimated (not proven) L; no global or worst-case guarantee is claimed.
4. Plan-listed references that could not be located as papers (WarpQuant) or verified at venue level (FAMPWQ@EMNLP,
   Kohli et al.@PMLR 328) must be re-checked before any write-up; YAQA/RSAVQ official code status must be checked
   before Wave 3 (official-vs-reimplementation labelling).

## Sources
- GPTQ–Babai: https://arxiv.org/abs/2507.18553 ; https://iclr.cc/virtual/2026/poster/10009876
- YAQA: https://arxiv.org/abs/2505.22988 ; https://proceedings.mlr.press/v306/tseng26b.html
- OAC: https://arxiv.org/abs/2405.15025 ; https://ojs.aaai.org/index.php/AAAI/article/view/33807
- GuidedQuant: https://arxiv.org/abs/2505.07004 ; https://proceedings.mlr.press/v267/kim25d.html
- RSAVQ: https://arxiv.org/abs/2510.01240 ; https://papers.neurips.cc/paper_files/paper/2025/file/022a921af644da887f5930377f9d53d6-Paper-Conference.pdf
- Q2N null-space PTQ: https://arxiv.org/abs/2506.11044
- SQuAT: https://arxiv.org/pdf/2610.31412
- LLVQ: https://arxiv.org/abs/2603.11021 ; GLVQ: https://arxiv.org/abs/2510.20984 ; D4 optimality / Kohli et al. citation: https://arxiv.org/pdf/2611.00100
- FAMPWQ: https://arxiv.org/pdf/2608.24945
- OptR: https://huggingface.co/papers/2608.02691
- WarpQuant model card: https://friendli.ai/models/HarimxChoi/WarpQuant-Qwen3.5-4B-R16E4V4
- Weng et al. 2020: https://ojs.aaai.org/index.php/AAAI/article/view/6105
- Taylor-bound certificates: https://arxiv.org/pdf/2605.10621 ; quantization moves: https://arxiv.org/abs/2609.09867
- Prompt geometry pull-back Fisher: https://arxiv.org/pdf/2611.37472
