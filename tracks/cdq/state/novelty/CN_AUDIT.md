# CN: CDQ prior-art and novelty audit (Type-1 root node)

- **Job:** CN, CDQ clean-room track. Gate: "Full-text/code novelty audit; no unresolved equivalent method".
- **Reviewer:** cn-audit-agent. **Threshold version:** CN-v1. **Audit date:** 2026-12-11 (UTC).
- **Inputs read:** `handoff_v3.1/01_CDQ/plan.md` (sha256 f17b311c…eefa8) and `handoff_v3.1/gate_evidence_schema.json` (sha256 0c09da9c…602c). I read no other track and no other repository content.
- **Verdict:** **PASS (scoped and preliminary).** I found no published or preprinted method equivalent to CDQ's core objective. Three works come close and limit what CDQ may claim (CFQ, Fair-GPTQ, LGP/FINE). Each needs a matched control before the paper makes any novelty statement. This is not novelty certification. See §6 for residual risks.

---

## 1. The claim under test (from plan §03, §07)

CDQ claims a weight-only, same-format discrete quantizer for LLMs. Its objective includes a **signed, teacher-relative finite-difference (edge) loss on scalar decision margins**:

L_diff = mean ωe Huber((Dq − Dθ)/σe), with D = m(x+) − m(x−).

The edges are **programmatically constructed counterfactual input pairs**: relevant edits flip the label, nuisance edits keep it. The objective also carries a pointwise anchor and a KL term. The plan claims novelty only for the joint combination of four elements:

- (a) the covariance mechanism, as an empirical finding;
- (b) controlled intervention graphs;
- (c) anchor-aware graph distortion;
- (d) same-format discrete code optimization.

It does not claim invention of Laplacians, finite differences, counterfactual evaluation, logit distillation, QAT or coordinate descent.

I split the claim into five atomic sub-claims for the search:

- **C1.** A quantization or compression objective that uses *paired inputs* (x−, x+).
- **C2.** The pair term preserves the *teacher's difference* (Dq → Dθ), as opposed to invariance (Dq → 0) or validity at one endpoint.
- **C3.** The pairs are *designed counterfactual/intervention edits* with checker-verified labels, split into relevant and nuisance edges. Random, augmented or arbitrary sample pairs do not count.
- **C4.** The loss is applied end-to-end at the *LLM decision-margin* level, combined with an anchor.
- **C5.** It is optimized over *integer codes or scales in a fixed deployable format*. LoRA, adapters and format changes do not count.

## 2. Search protocol (what was done, honestly)

- **Tools:** web search in standard and extended modes, covering arXiv, ACL Anthology, OpenReview, PMLR, CVF, NeurIPS and GitHub. I used the Semantic Scholar citation API for citations of QDPO [5] and Jacobian Matching [8], `gh` repository search, `git clone` of one official repository, and `pdftotext` on two PDFs.
- **Query families**, roughly 35 queries, all run on 2026-12-11:
  - counterfactual quantization LLM;
  - contrastive or pairwise distillation for quantized LLMs;
  - QDPO and token flipping;
  - causal, interchange-intervention and counterfactual distillation;
  - relational KD with quantization;
  - Jacobian, Sobolev and finite-difference distillation with quantization;
  - YAQA, GuidedQuant, Fisher and Hessian PTQ;
  - reasoning-aware, on-policy and self-generated calibration;
  - minimal pairs and contrast sets with quantization;
  - circuit-aware quantization;
  - fairness-aware quantization with counterfactual pairs;
  - reward-model quantization and pairwise margins;
  - steering and refusal directions under quantization;
  - boundary-supporting samples;
  - knowledge editing with quantization;
  - consistency, paraphrase and invariance regularization with quantization;
  - paired-prompt GPTQ Hessian augmentation;
  - margin-aware PTQ;
  - OpenReview ICLR 2027 submissions;
  - the "CDQ" and CDQuant name collision.
- **Depth:**
  - I read the **method sections or equations** of the closest works: CFQ (HTML plus official code), Fair-GPTQ (PDF §3), FINE/LGP (HTML plus PDF Eq. 9–11), QDPO (HTML Eq. 5), CAQ (HTML Eq. 7), CoD (HTML Alg. 1), CofFeQA (HTML, partial), Wu et al. 2023 (PDF, partial), CR-QAT (HTML Eq. 9), Noda 2026 (HTML Eq. 6 and 9), OnQ (HTML), and Jacobian-guided noise injection (HTML).
  - The other works are **abstract-level** and are marked as such in the matrix.
- **Not done:**
  - This is not an exhaustive arXiv listing crawl or a PRISMA-style systematic review.
  - I inspected no code except CFQ. The GitHub API was not enabled for other repositories, and I cloned only CFQ.
  - I could not read the CL-Calib, YAQA, GuidedQuant, LFQ, G²PTQ and DPQ full texts in this session. All of them are pointwise objectives at abstract level.
  - I did not search non-English venues.

## 3. Novelty matrix

Depth codes:

- **F** = full method or equations read.
- **C** = official code inspected.
- **A** = abstract, indexed summary or prior knowledge only.

| # | Work (citation, link) | Depth | What it optimizes | Overlap with CDQ | Decisive difference | Control CDQ must include |
|---|---|---|---|---|---|---|
| 1 | **CFQ: "When Bits Break Recourse: Counterfactual-Faithful Quantization"**. Yahyati, Lamaakal, El Makkaoui, Ouahbi. arXiv 2605.17160 v4 (Aug 2026). https://arxiv.org/abs/2605.17160. Code: github.com/Ism-ail11/Counterfactual-Faithful-Quantization @8aef347 | F+C | Mixed-precision QAT (LSQ/PACT, Gumbel bit choice): L_task(x) + η·CE(f_q(x+δ_fp), y_tgt) + optional hinge margin at x+δ_fp + optional student/teacher action matching + λ·BitCost. CF-PTQ variant: calibration set = factuals ∪ teacher counterfactual points with pointwise logit MSE. Bit allocation by ‖∇_W L_valid‖ at counterfactual points (knapsack). | **Highest conceptual overlap.** It is a counterfactual-aware quantization objective (C1 partial, C5 partial). Its margin-based sufficient condition (m > 2ε) parallels CDQ Prop. 2/3. Its counterfactual-sensitivity knapsack overlaps CDQ **path C**. | Tabular and image classifiers, no LLMs. Counterfactuals come from gradient recourse search, not programmatic semantic edits. **No term couples f(x) and f(x′)**: validity is pointwise at the counterfactual point. Code check: `training.py` lines 300–335 and `ptq.py` lines 147–199 contain only pointwise CE, hinge and MSE. There are no nuisance edges and no teacher-difference target. | (i) "CF-augmented pointwise" arm: identical endpoints, λD = 0. This is already in plan §05 and must be named as the CFQ/CF-PTQ analogue. (ii) Path C must compare against CFQ-style counterfactual-sensitivity allocation, not only Fisher. (iii) Cite CFQ for the margin-bound proposition. |
| 2 | **Fair-GPTQ: Bias-Aware Quantization for LLMs**. Proskurina, Metzler, Velcin. arXiv 2509.15206 v2. https://arxiv.org/abs/2509.15206 | F | Layer-wise GPTQ/OBS: ‖WX0−W′X0‖² + ‖WX1−W′X1‖² + α‖W′(X0−X1)‖² over stereotype/anti-stereotype sentence pairs (CrowS-Pairs, StereoSet). H = 2(X0X0ᵀ+X1X1ᵀ) + 2αΔXΔXᵀ, with nonzero gradient J = 2αWΔXΔXᵀ giving a debiasing pre-update. | **Closest structural overlap:** an LLM PTQ objective with a paired-input difference term on minimally edited inputs (C1, C3 partial, C5). | The pair term drives the *quantized* layer response to the difference toward **zero** (invariance or debiasing), not toward the teacher's difference (C2 absent). It is layer-wise and linear on activations, not on end-to-end decision margins (C4 absent). There is no anchor/contrast decomposition and no relevant-versus-nuisance split. **Caution:** dropping J (setting it to 0) gives a *preservation* variant, ‖(W−W′)X0‖² + ‖(W−W′)X1‖² + α‖(W−W′)ΔX‖². That is exactly GPTQ with Hessian X0X0ᵀ + X1X1ᵀ + αΔXΔXᵀ, a trivial layer-wise "differential GPTQ". CDQ cannot claim this layer-wise form. | **Mandatory "differential-Hessian GPTQ" control:** GPTQ with H augmented by αΔXΔXᵀ from CDQ's own fit pairs, matched pairs and bits. Also report the Fair-GPTQ invariance variant on nuisance edges only. If CDQ does not beat this cheap control on held-out DNR and retention, the method claim fails. |
| 3 | **FINE / LGP: "Fitting Is Not Enough: Smoothness in Extremely Quantized LLMs"**. Xu, Han, Li, Li, Che. arXiv 2605.08894. https://arxiv.org/abs/2605.08894. Code: github.com/xuyuzhuang11/FINE (not inspected) | F | PTQ (OmniQuant base, W2A16, g128): ‖zθ − zθ̂‖² + α1‖∇_X f_θ − ∇_X f_θ̂‖², i.e. teacher-matched input-gradient preservation per layer. QAT variant (LGR): gradient-norm penalty. | Infinitesimal analogue of CDQ's differential objective in **LLM PTQ** (C2 in the infinitesimal limit, C4 partial, C5 partial). It is the strongest LLM-specific "derivative matching" prior art. | Uses full input gradients of the LM loss on generic text: no designed finite edits, no decision margins, no anchor/contrast split. The finite edit versus Jacobian question (idea-bank item 18) remains open. | Implement **LGP-style gradient preservation** and a **directional JVP along the actual edit direction** (embedding difference) at matched compute. This is plan E13; it must be named LGP and Jacobian Matching. |
| 4 | **Knowledge Transfer with Jacobian Matching**. Srinivas & Fleuret, ICML 2018. https://proceedings.mlr.press/v80/srinivas18a.html. Also Sobolev training (Czarnecki et al., NeurIPS 2017) and GKD for PLMs (Wang, Li, Sun, NeurIPS-W 2022, arXiv 2211.01071) | A (well known) | Match input–output Jacobians (‖∇x fT − ∇x fS‖²). The paper shows equivalence to distillation with input noise. | Derivative matching equals the infinitesimal-edge version of L_diff. | Not quantization. Random or infinitesimal directions, not semantic counterfactual edits. | Same as #3. The random-direction JVP control (idea 17) is required. |
| 5 | **What Mechanisms Does Knowledge Distillation Distill?** Wu, Lubana, Mlodozeniec, Kirk, Krueger. UniReps 2023, PMLR v243. https://proceedings.mlr.press/v243/wu24a/wu24a.pdf | F (partial) | Evaluates student–teacher *shared invariance to counterfactual changes of latent variables*. Compares logit KD, Jacobian matching and CRD on synthetic datasets. | Same framing: fidelity measured by response to counterfactual latent edits (C3 as evaluation). | Evaluation only. No paired-difference loss, no quantization, no LLM-scale experiments. | Cite as conceptual precedent for counterfactual fidelity. Do not claim "first to measure counterfactual fidelity of compressed models". |
| 6 | **QDPO: Improving Conversational Abilities of Quantized LLMs via Direct Preference Alignment**. Lee et al., ACL 2024. https://aclanthology.org/2024.acl-long.612/ | F | DPO-style loss on (y_w = FP greedy response, y_l = quantized greedy response) for the *same prompt*. QAT with STE on all weights (LoRA variant in appendix). Widens top-1/top-2 gaps to reduce token flipping. | Pairwise and margin-oriented objective for quantized LLMs (a margin-like element of C4, plus C5 via STE). | Pairs are **responses on the same input**, not edited inputs. No teacher-difference matching. It is QAT, not same-format code refinement. | QDPO-style arm at matched tokens and compute (plan E13). It must also be compared to CDQ's optional L_margin term to show that the gain is not margin widening. |
| 7 | **Relational Knowledge Distillation (RKD)**. Park et al., CVPR 2019, arXiv 1904.05068. Relational and CKA variants under quantization: GRACE (arXiv 2601.22709, VLM QAT), "Beyond Output Matching" (arXiv 2606.05682, NVFP4 QAD with CKA), Noda 2026 (#16) | A | Match pairwise distances and angles (RKD) or Gram/CKA structure between teacher and student representations over **arbitrary sample pairs** in a batch. | Relation-preserving objective (C1 and C2 in spirit, unsigned). | Pairs are random or batch pairs, not designed interventions. The relations are distances, kernels or angles of embeddings, not signed decision-margin differences. **Analytic note:** a signed squared loss on δ summed over the *complete* graph equals 2n·Σ(e_i − ē)², i.e. centered pointwise error. Relational losses on dense random pairs therefore collapse toward pointwise fidelity modulo common mode. Any CDQ benefit must come from the *sparse designed* edges. | **Shuffled-edge and random-pair (RKD-like) controls** with the same endpoint multiset (plan E06). Add a dense "all pairs in batch" arm to demonstrate the reduction empirically. |
| 8 | **Enhancing PTQ Calibration through Contrastive Learning (CL-Calib)**. Shang, Liu, Kompella, Yan, CVPR 2024. https://mlanthology.org/cvpr/2024/shang2024cvpr-enhancing | A | InfoNCE-style mutual-information objective between pre- and post-quantization activations. Other samples act as negatives. | Contrastive PTQ calibration. | Contrast is FP versus quantized views of the same sample. No counterfactual edits, no teacher-difference target. CNN/ViT scale. | Plan's matched contrastive control (§06 [7]). A low-cost token-level InfoNCE arm on the same endpoints is sufficient. |
| 9 | **CoD: Few-Shot KD of LLMs with Counterfactual Explanations**. Hamman et al., arXiv 2510.21631, NeurIPS 2025 workshop. https://arxiv.org/abs/2510.21631. Code: github.com/FaisalHamman/CoD | F | Few-shot task KD with label-flipping counterfactual explanations (LLM-generated, teacher-validated), each in the same minibatch as its original. Loss: CE + KL (+ layer-wise MSE), **applied pointwise** to both endpoints. | Uses counterfactual pairs to transfer the teacher's decision boundary (C1, C3). | Distillation into a smaller architecture, not quantization. **No term on the difference** between x and x′. | Exactly the plan's "identical endpoints, pointwise KL + anchor" arm. Name it the CoD-analogue. |
| 10 | **CofFeQA: Counterfactual-Guided Few-Shot Distillation for LLM QA**. Kehelella & Dutta, arXiv 2610.12837 (Oct 2026). https://arxiv.org/abs/2610.12837 | F (partial) | Counterfactual context edits filtered by a teacher Context-Following-Difficulty score. CE + KL on factual ∪ counterfactual. | Counterfactual context edits for LLM compression by distillation (C3). It reports margin-dependence of distillation success. | No difference term, no quantization. | Same as #9. Consider CFD-style teacher filtering as an alternative to the teacher-margin filter (sensitivity analysis). |
| 11 | **Causal Distillation for LMs (DIITO)**. Wu, Geiger et al., NAACL 2022, arXiv 2112.02505. Interchange Intervention Training (Geiger et al., ICML 2022) | A | KD plus a loss matching student and teacher logits **under interchange interventions** on aligned internal states. | Intervention-based objective that transfers the teacher's causal structure (C3 at the internal level). | Interventions are on internal representations, not input edits. Distillation, not quantization. | Discuss in related work. An optional internal-interchange control is not required. |
| 12 | **In-Distribution Consistency Regularization for QAT (CR-QAT)**. Pang, Cai, Wu, Zhang, arXiv 2402.13497 v2 (2025) | F | KL(student(x¹), teacher(x²)) across two augmented views. QAT on CNNs. | Paired-input term in quantization (C1). | Enforces **invariance** across nuisance views, i.e. the counterfactual logit pairing family. No teacher-difference target, no relevant edits. | Nuisance-only arm with target 0 (invariance) versus CDQ's Dθ target (plan E14 nuisance-only arm, plus a CLP-style variant). |
| 13 | **Counterfactual Logit Pairing**. Garg et al., 2019, arXiv 1809.10610. Also counterfactual role-reversal distillation (Gupta et al., Findings ACL 2022) | A | Penalize \|f(x) − f(x_cf)\| for attribute-swapped pairs (fairness invariance). Distillation with counterfactual augmentation. | Paired counterfactual inputs in the loss (C1, C3). | Invariance target, not preservation. Not quantization. | Covered by #12's control. |
| 14 | **CAQ / AAQ: Safety-Preserving PTQ via Contrastive Alignment Loss**. Wee et al., arXiv 2511.07842 (v5, Mar 2026). https://arxiv.org/abs/2511.07842 | F | KL(p_FT‖p_Q) on top-k − α·KL(p_PT‖p_Q) on difference tokens. Contrast between **models** on the same input. OSTQuant + GPTQ, W4A4. | "Contrastive" PTQ for LLM behavior preservation. | No paired inputs. Contrast is across checkpoints. | None beyond the generic KL baseline. Cite only. |
| 15 | **LFQ: Logit-aware Final-block Quantization**. Lee, Yang, Choi, Yang, ICML 2026 (PMLR v306), arXiv 2605.29756 | A | Final block trained with CE against FP logits; earlier blocks use block MSE. | Logit-level objective in block-wise PTQ (C4 pointwise). | Pointwise, no pairs. | Plan [9]: the same logit objective without edges is the λD = 0 arm. |
| 16 | **Cross-Layer Error Compensation and Finite-Sample Feature-Statistics Matching**. Noda, arXiv 2607.14630 (Jul 2026) | F | Accumulated-error loss + mean/covariance/**centered-kernel (token Gram)** matching + top-k KD. Mirror descent on binary codes. | Kernel (pairwise-token) relation preservation in LLM quantization, with discrete codes (C5). | Relations over arbitrary tokens, not designed edits. Unsigned Gram, hidden features only. | Covered by #7's dense-pair control. |
| 17 | **YAQA: Model-Preserving Adaptive Rounding**. Tseng, Sun, De Sa, ICML 2026, arXiv 2505.22988 | A | Adaptive rounding with Kronecker-factored Hessian of the full-model KL. | Same-format code selection driven by end-to-end loss (C5). It is the strongest pointwise competitor. | Pointwise KL Hessian, no pairs. | Strong external baseline at the same format if code is compatible (QTIP/incoherence format may differ). Otherwise use its KL-Hessian sketch inside CDQ's format. |
| 18 | **GuidedQuant**. Kim et al., ICML 2025, arXiv 2505.07004 | A | Layer objective weighted by end-loss gradient saliency (Fisher-like). | End-loss-aware PTQ. | Pointwise. | GuidedQuant- or Fisher-weighted GPTQ baseline with matched calibration (the plan's Fisher comparison). |
| 19 | **Target-Aware Calibration Data Selection (DPQ)**. Yang et al., Findings EMNLP 2026 (arXiv 2608.21019). https://aclanthology.org/2026.findings-emnlp.670/ | A | Selects high-doubt (boundary) examples plus generic anchors for calibration to preserve confidence, margins and abstention. | Margin and boundary preservation through calibration choice. | Data selection only, no paired loss. | **Calibration-content control:** standard GPTQ/OmniQuant calibrated on the CDQ pair endpoints, plus a DPQ-style boundary mix. |
| 20 | **On-policy, reasoning-aware and task-aware calibration**. OnQ (Zheng et al., arXiv 2610.29378, F); AYOT/ScaleQ-1.58 (arXiv 2608.01078, A); llm-compressor RAC (RFC #2974 / PR #3417, A); FidelityQ (arXiv 2610.14934, A); FragCal-DC (arXiv 2611.11079, NeurIPS 2026, A) | F/A | Self-generated trajectories, on-policy KD (OnQ: dynamic KL with STE on weights and scales), divergence-ranked or task-informed calibration. | Changes *what* is calibrated on, toward behavior preservation. | All pointwise. No paired edits. | Equal-token, task-matched calibration control. Optionally an on-policy KD arm, to show that gains are not from "more relevant data". |
| 21 | **CDQuant: Greedy Coordinate Descent for Accurate LLM Quantization**. Nair & Suggala, NeurIPS 2024, arXiv 2406.17542 | A | Greedy coordinate descent on integer codes for the layer-wise GPTQ objective. | **Solver A** (discrete coordinate refinement of codes initialized from GPTQ). | Layer-wise reconstruction objective, no pairs. | Do not claim solver novelty. Cite CDQuant (and AdaRound/OBQ). The λD = 0 arm with the same solver is the key control. **The name "CDQ" collides with "CDQuant"; consider renaming.** |
| 22 | **Phenomenon and diagnostic prior art:** "The Vulnerability Window" (Shewale et al., arXiv 2611.27155): flip rate ≈ Φ(−\|m\|/σ) for quantized reward-model pairwise decisions. "Is 4-Bit Quantization More Than Noise…" (Kaya, arXiv 2611.22186): matched shuffled/Gaussian/scaled error perturbations. "The Illusion of Equivalency" (arXiv 2607.08734). Compressed Causal Reasoning (arXiv 2512.13725). Why Does PTQ Work? (arXiv 2609.11716) | A | Diagnostics only. | Overlaps **RQ1 / E03 / E04**: margin-conditioned flip models and matched-perturbation nulls already exist. | None propose a paired-difference objective or the covariance (e+, e−) decomposition across edited inputs. | E03/E04 must cite these, use their matched-perturbation design as the baseline null, and show that within-pair covariance predicts beyond margin plus marginal error scale. |
| 23 | **Other screened works, not equivalent:** Concrete Score Distillation (arXiv 2509.25837; logit differences across *vocabulary* pairs, same input). Jacobian-guided Noise Injection (arXiv 2608.20988; softmax-Jacobian noise before PTQ). Perturbing Inputs Improves Pretraining Distillation (arXiv 2611.11598; pointwise KD on perturbed inputs). TACQ, Task-Circuit Quantization (arXiv 2504.07389; task-circuit weights kept at higher precision). G²PTQ (arXiv 2609.31009). EfficientQAT, OmniQuant, QuIP, GPTQ, PD-Quant (plan [1]–[4], [6]). Qimera boundary samples (NeurIPS 2021). Steering under compression (arXiv 2609.06473). Fair/safety critical-weight protection (arXiv 2601.12033) | A | Pointwise, single-input or non-quantization. | Peripheral. | No paired-difference objective. | Standard baselines already in plan §08. |

### Verification of plan §06 references

All 14 references resolve to real works with matching descriptions:

- [5] QDPO is ACL 2024, pages 11346–11364.
- [7] is CL-Calib, CVPR 2024.
- [9] is LFQ, PMLR v306.
- [10] G²PTQ, [11] Why PTQ Works, [13] Compressed Causal Reasoning and [14] Cross-Layer Error Compensation exist with the stated arXiv IDs.
- [12] exists in ACL Anthology as 2026.findings-emnlp.670 (also arXiv 2608.21019).

The plan should add CFQ, Fair-GPTQ, FINE/LGP, CDQuant, CoD, RKD and Wu et al. 2023.

## 4. Analytic reductions that bound the novelty claim

These are elementary, but a reviewer will raise them. They define which controls separate CDQ from prior art.

1. **Squared differential = pointwise + cross-term.** δ² = e+² + e−² − 2e+e−. With squared (non-Huber) loss, λD·δ²/σ² equals an extra pointwise weight λD/σ² on each endpoint, minus a covariance reward 2λD·e+e−/σ². The only information beyond a reweighted anchor is the within-pair cross term.
   - Required: a **"diagonal-matched" control** that keeps the λD (e+² + e−²)/σ² part and drops the cross term. With Huber, use the same per-endpoint normalization. Without it, a gain could simply be anchor reweighting.
2. **Dense graphs reduce to centered pointwise error.** The complete-graph Laplacian is nI − 11ᵀ. RKD/CKA-style "all pairs" losses therefore penalize error variance, i.e. pointwise fidelity modulo common mode. CDQ's content lies in **sparse, semantically designed** edges.
   - Required: true edges versus shuffled edges versus dense all-pairs, all on the same endpoint multiset.
3. **Layer-wise linearization collapses to Hessian augmentation.** At a single linear layer, the preservation form of a pair loss is GPTQ with H + αΔXΔXᵀ. This is Fair-GPTQ's Hessian without its debias gradient.
   - CDQ's claim must rest on the **end-to-end nonlinear margin-level** edge loss, optimized over codes.
   - Required: the differential-Hessian GPTQ control (#2).
4. **Infinitesimal limit equals Jacobian matching.** For small edits, δ ≈ (J+ − J−)Δw ≈ directional derivative matching.
   - Required: directional-JVP and LGP controls (#3, #4). The finite edit versus JVP gap (idea 18/19) must be measured, not asserted.

## 5. Verdict and scope

- **Equivalent method found:** none.
  - No prior work, as far as this audit could find, optimizes quantized LLM weights or codes with a **signed, teacher-relative difference loss on decision margins across designed counterfactual input pairs (relevant and nuisance edges), combined with a pointwise anchor**. Sub-claims C2, C3, C4 and C5 do not co-occur in any screened work.
  - C1 (paired inputs in a quantization objective) is **not novel**. It appears in Fair-GPTQ (invariance), CR-QAT (invariance) and CFQ (counterfactual-augmented, pointwise).
- **Near-equivalents that limit claims:**
  1. CFQ: counterfactual-aware quantization, margin sufficient condition, counterfactual-sensitivity bit allocation. This **weakens path C** and Proposition 2/3 novelty.
  2. Fair-GPTQ: a paired-input difference term inside GPTQ. The layer-wise form of CDQ is a trivial variant of it.
  3. FINE/LGP: teacher-matched input-gradient preservation in LLM PTQ, the infinitesimal analogue.
  4. CDQuant: coordinate-descent solver prior art.
  5. Vulnerability Window and matched-perturbation papers: margin-based flip prediction and matched-noise nulls, which weaken RQ1 framing novelty.
- **Status:** PASS for the CN literature/code gate, **scoped to**: "the joint method and empirical claims as stated in plan §07, with the citations and controls listed here". This is a preliminary novelty view, not certification. Empirical separation (E06, E13, E14) remains a hard requirement. If any mandatory control in §7 matches CDQ within CI, the novelty claim must be withdrawn, per plan §07 and §12.

## 6. Residual risks

- **R1. Search incompleteness.** Web-search based, about 35 queries, no full arXiv listing crawl. OpenReview ICLR 2027 coverage is shallow, and conference proceedings and preprints from December 2026 onward are not covered.
  - Re-run the targeted search before freeze (CFREEZE) and before submission. Run a Semantic Scholar citation sweep of CFQ, Fair-GPTQ, FINE and Jacobian Matching.
- **R2. Abstract-only depth for pointwise competitors.** YAQA, GuidedQuant, LFQ, G²PTQ, DPQ and CL-Calib were read at abstract depth only. They are unlikely to be equivalent, since all are pointwise in input, but their full text was not verified.
- **R3. Code inspection limited to CFQ.** FINE, CoD and OnQ code was not inspected because GitHub API access was not enabled. A hidden pairwise term in their code is unlikely but unverified.
- **R4. Concurrent work.** The topic area (counterfactual-faithful compression, margin-flip analysis, counterfactual distillation) shows rapid 2026 activity, including CFQ, CofFeQA, Vulnerability Window and matched perturbations. The probability that an LLM version of CFQ, or a "preservation Fair-GPTQ", appears before submission is material.
- **R5. Reviewer reduction argument.** Reductions §4.1–4.4 may lead reviewers to call CDQ "reweighted distillation plus Hessian augmentation" unless the diagonal-matched and differential-Hessian controls are reported.
- **R6. Naming.** "CDQ" is close to "CDQuant" (NeurIPS 2024), which is also a coordinate-descent quantizer. Renaming is recommended to avoid confusion.
- **R7. Path C.** Path C (anchor/contrast rate allocation) has a direct antecedent in CFQ's counterfactual-sensitivity knapsack. Retain it only with a CFQ-style allocation control.

## 7. Required controls (to be carried into E05/E06/E13/E14/E19)

1. **λD = 0, identical endpoints, same solver and budget** (CoD/CF-PTQ analogue). Already in the plan.
2. **Diagonal-matched control:** remove only the cross term e+e− (§4.1).
3. **Differential-Hessian GPTQ** (preservation Fair-GPTQ, H + αΔXΔXᵀ from the same fit pairs). Also the Fair-GPTQ invariance variant on nuisance edges.
4. **Shuffled edges, random pairs and dense all-pairs** (RKD/CKA analogue), same endpoint multiset.
5. **Directional JVP along the edit embedding difference, plus LGP-style input-gradient preservation**, matched compute.
6. **QDPO-style preference arm and CDQ L_margin-only arm** (separates margin widening from contrast preservation).
7. **Nuisance-only invariance arm (target 0, CLP/CR-QAT style) versus Dθ target.**
8. **Calibration-content controls:** pair endpoints as plain GPTQ/OmniQuant calibration; DPQ-style boundary mix; equal-token task-matched or on-policy calibration.
9. **Strong pointwise end-to-end baselines in the same format:** a YAQA- or GuidedQuant-style KL/Fisher-weighted rounding, and the LFQ-style logit objective.
10. **For path C:** CFQ-style counterfactual-sensitivity bit allocation versus Fisher versus CDQ anchor/contrast allocation.
11. **For E03/E04:** the matched-perturbation null of arXiv 2611.22186, and the margin-only flip predictor Φ(−|m|/σ) of arXiv 2611.27155 as the baseline that covariance must beat.

## 8. Sources consulted (primary URLs)

- arxiv.org/abs/2605.17160 (+ github.com/Ism-ail11/Counterfactual-Faithful-Quantization @8aef347b)
- arxiv.org/abs/2509.15206
- arxiv.org/abs/2605.08894
- proceedings.mlr.press/v80/srinivas18a.html
- proceedings.mlr.press/v243/wu24a/wu24a.pdf
- aclanthology.org/2024.acl-long.612 (arXiv 2407.03051)
- arxiv.org/abs/1904.05068
- mlanthology.org/cvpr/2024/shang2024cvpr-enhancing
- arxiv.org/abs/2510.21631
- arxiv.org/abs/2610.12837
- arxiv.org/abs/2112.02505
- arxiv.org/abs/2402.13497
- arxiv.org/abs/1809.10610
- arxiv.org/abs/2511.07842
- proceedings.mlr.press/v306/lee26bi.html (arXiv 2605.29756)
- arxiv.org/abs/2607.14630
- arxiv.org/abs/2505.22988
- arxiv.org/abs/2505.07004
- aclanthology.org/2026.findings-emnlp.670
- arxiv.org/abs/2610.29378
- arxiv.org/abs/2608.01078
- github.com/vllm-project/llm-compressor/issues/2974
- arxiv.org/abs/2610.14934
- arxiv.org/abs/2611.11079
- arxiv.org/abs/2406.17542
- arxiv.org/abs/2611.27155
- arxiv.org/abs/2611.22186
- arxiv.org/abs/2607.08734
- arxiv.org/abs/2512.13725
- arxiv.org/abs/2609.11716
- arxiv.org/abs/2609.31009
- arxiv.org/abs/2509.25837
- arxiv.org/abs/2608.20988
- arxiv.org/abs/2611.11598
- arxiv.org/abs/2211.01071
- arxiv.org/abs/2601.22709
- arxiv.org/abs/2606.05682
- arxiv.org/abs/2601.12033
- arxiv.org/abs/2504.07389
- Semantic Scholar citations API for arXiv:2407.03051 and arXiv:1803.00443
