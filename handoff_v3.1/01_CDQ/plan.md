## Schedule revision V2 — authoritative
The root ORCHESTRATION.md and local job_graph.csv replace all old blanket Wave 1/G1 waiting rules. The two tracks remain independent. Per-family releases are early DEV validation; final test is locked until CFREEZE.

# CDQ | Counterfactual Differential Quantization
## Research Master Plan • Independent clean-room track • 11/12/2026

**Working paper title:** Beyond Pointwise Fidelity: Preserving Counterfactual Response Geometry in Low-Bit Language Models.
**Status:** Proposed research; not a validated LLM method. Target: NeurIPS Strong Accept / outstanding-quality scientific evidence. Acceptance cannot be guaranteed.
**Deliverable:** One independent research program, two gated waves, reproducible implementation contract. No existing solution, research finding, or source code in the user's repository has been read or reused. Independence of design is established by process, not by a claim of non-overlap with unread work. Public literature is used solely to check scientific positioning.

### Executive decision
Study the degradation of a model's response to controlled input edits, not only its average output discrepancy. Develop a discrete, same-format weight quantizer whose objective preserves both individual predictions and the difference in decision margins across a structured pair of contexts. The main method must change integer codes and optionally scales, not add inference-time adapters. It must beat equal-data, equal-compute pointwise distillation and Jacobian/contrastive controls, otherwise the method is not a sufficiently strong paper.

### What would make this a research breakthrough?
1. A reproducible empirical phenomenon: low-bit compression disproportionately corrupts meaning-sensitive response contrasts even after controlling for pointwise divergence and full-precision margin.
2. A mathematical account: the covariance of quantization errors across paired inputs governs differential distortion, and cancellation or amplification is invisible to marginal error statistics.
3. A practical solver that allocates the existing discrete code budget to preserve these contrasts, improving held-out response fidelity without sacrificing ordinary language modeling or increasing deployed model size.
4. A negative-result-aware test of when the phenomenon is absent, including shifts of edit type, model family and quantizer. If it is not reproducible, stop rather than write a misleading paper.

### Handoff boundary
New empty workspace or separate clean branch, suggested name research/cdq-cleanroom. Do not import existing repository findings, plans, checkpoints, or code. Public baseline implementations are allowed and must be pinned. New chat should receive this plan plus the execution prompt and synthetic reference check. No agent should assume a result exists until the corresponding artifact is present.

---PAGE---
# 01 | First principles: what is lost?
A model is a conditional distribution p(y|x), not merely a matrix of weights. Quantization replaces a high-precision parameter vector θ by a representable vector θq. Standard reconstruction penalizes W−Wq or activations, and pointwise distillation penalizes output divergence for each sampled x. These are legitimate objectives; sufficiently accurate uniform pointwise approximation would also preserve every contrast. However, finite calibration coverage and a tight bit budget mean that average fidelity alone does not select which relations between outputs to prioritize.

Consider two short prompts with identical surface structure. In x−, a fictional ticket has status CLOSED and the instruction asks whether the holder can enter. In x+, only CLOSED becomes OPEN, and the stated rule changes the correct answer from B to A. A teacher may strongly prefer B in x− and A in x+. A quantized model could preserve many easy predictions yet lose this response. The important object is the transition, not merely either context in isolation. A complementary nuisance edit, such as swapping an irrelevant name while retaining all relevant rules, should leave the decision unchanged.

### Definitions (scalar decision margin)
For a fixed candidate pair a,b and context x, define mθ(x) = log pθ(a|x) − log pθ(b|x). For single-token labels this is exactly zθ,a(x) − zθ,b(x), invariant to a shared logit offset. For multi-token candidates use a fixed scoring convention, sum of conditional log-probabilities including EOS if required; do not mix length-normalized and unnormalized scores across systems. Begin with single-token labels validated per tokenizer and chat template.
For an oriented edge (x−,x+), let Dθ = mθ(x+) − mθ(x−), and e± = mq(x±) − mθ(x±). The differential error is δ = Dq−Dθ = e+−e−. The pair midpoint error is a = (e++e−)/2. This is a finite input edit, not a claim about an internal causal mechanism. Semantic edit labels are checked by a program or independent annotation; teacher contrast and ground truth are separately recorded.

### Failure modes
Common-mode error shifts both decisions but preserves contrast; differential error can flatten or reverse the response. A model can preserve a contrast while getting both labels wrong, so an anchor objective is mandatory. Large teacher margins can make even a poor contrast harmless for a binary decision; tiny margins can produce flips without meaningful semantic degradation. Stratify by teacher margin, teacher correctness, edit type, length and domain.

### Falsifiable research questions
RQ1: After matching pointwise squared margin error / KL and teacher margin, do methods differ in differential distortion and paired correctness? RQ2: Is that variation explained by within-pair error covariance rather than a trivial change of sample difficulty? RQ3: Does deliberate optimization of the paired geometry improve genuinely unseen edits and external tasks at equal cost? RQ4: Under what circumstances does pointwise calibration already suffice?

---PAGE---
# 02 | Mathematical framework and limits
### Proposition 1 — covariance decomposition (exact)
For a random paired context and scalar e+, e− with finite second moments, E[δ²] = E[e+²] + E[e−²] − 2E[e+e−]. Equivalently, Var(δ) = Var(e+) + Var(e−) − 2Cov(e+,e−), with squared mean difference added for E[δ²]. Proof: expand (e+−e−)² and take expectations. Two quantizers with equal marginal second moments may have different differential risk. This identity is elementary; the scientific contribution would be its empirical predictive power under compression and its successful operationalization, not the identity alone.

### Proposition 2 — exact anchor / contrast decomposition
(e+²+e−²)/2 = a² + δ²/4. Also max(|e+|, |e−|) = |a| + |δ|/2. Thus a pairwise sign decision is preserved at both endpoints if |a| + |δ|/2 < min(|mθ(x+)|, |mθ(x−)|). Sufficient, not necessary. Proof follows from e± = a ± δ/2 and the triangle inequality (the maximum identity is exact for real scalars). A loss on δ alone leaves the common offset unidentified.

### Proposition 3 — margin-conditioned risk bound
For τ>0, let S be the event of a teacher/student contrast-direction disagreement with ties counted as failure. S is contained in {|Dθ|≤τ} ∪ {|δ|≥τ}. Hence P(S) ≤ P(|Dθ|≤τ) + E[δ²]/τ², capped at one. For both endpoint signs use E[(|a|+|δ|/2)²] and the minimum endpoint margin in place of Dθ. These are bounds under the same evaluation distribution, not out-of-distribution guarantees; empirical bounds may be loose. Report the bound and its slack, not just the theorem.

### Graph generalization
Nodes are prompts (optionally each candidate pair is a separate graph); B is an oriented incidence matrix; Λ is a diagonal matrix of positive fixed edge weights. Let e be the vector of errors on node margins. Then ||Λ^(1/2)Be||² = eᵀL e, with L=BᵀΛB positive semidefinite. On a connected graph L has a constant nullspace; anchors pin this component. For a connected component with n nodes, λ₂(L)>0 yields ||e−mean(e)1||² ≤ eᵀL e / λ₂(L). On a disconnected graph apply componentwise, never claim global connectivity. For nonnegative edge weights and node anchor γ>0, H=γI+L is positive definite. Dense graph construction is unnecessary; use sparse edges.

### Local parameter geometry
With a small block perturbation Δw and node Jacobian J = ∂m/∂w, approximate e ≈ e₀+JΔw. The differential curvature is JᵀLJ = (BJ)ᵀΛ(BJ). It emphasizes changes between paired sensitivities, not simply individual J norms. This is Gauss–Newton curvature of a squared finite-difference loss, not the exact Hessian of the LLM. At 2 bits linearization can fail; actual quantized forward evaluations and trust regions are required.

---PAGE---
# 03 | Method: CDQ objective and code format
### Primary objective
For a fixed calibration graph and ordinary text C, optimize θq over the same discrete representable set as the baseline:
L = λK L_KL + λA L_anchor + λD L_diff + λM L_margin + λR L_reg.
L_KL = mean token-level KL(pθ || pq) on ordinary text and paired contexts, at temperature 1; if top-k compression is used, include a residual mass bucket and name this approximation. L_anchor = mean Huber(e+,h)+Huber(e−,h), averaged over the endpoints. L_diff = mean ωe Huber(δ/σe,h); for nuisance edges use Dθ as target, not force zero when teacher is noninvariant. σe = max(1, |Dθ|) for initial normalized variant, plus unnormalized evaluation. ωe chosen from edit-type balancing, fixed before validation; no teacher/test-dependent adaptive weighting after selection. h=1 for normalized margins. L_margin = mean relu(κe−sign(mθ)mq)² on teacher-correct endpoints with |mθ|≥0.5, κe=min(0.5, |mθ|). This term is optional; ablate and do not mistake it for differential matching. L_reg = mean ((s−s0)/s0)² if scales are learned. Teacher errors remain teacher errors; separately evaluate against known truth.
Initial grid: λK=1, λA=0.25, λD∈{0,0.1,0.3,1}, λM∈{0,0.1}, λR=0.01. Normalize each term by its defined count and report raw units. λD=0 with same optimizer/data is the crucial control. No test-set tuning. Select from development set on a Pareto rule; reserve final benchmark until config freeze.

### Format / deployment contract
Start with groupwise affine integer format compatible with a chosen GPTQ-like backend: Wq = s(q−z), q∈{0,…,2^b−1}, s>0, group size 128 along input channels. Read the actual baseline packer conventions for z, padding and transposition. Freeze q domain, group size, exclusion list, embeddings/head precision, KV precision and packing across CDQ and matched baseline. First target W3A16, then W2A16 and W4A16; use BF16 activations and FP32 accumulation for losses. No extra matrices, adapters, routers or inference-time teacher. Code/scale replacement alone adds no new inference operations in principle; actual speed must be measured.
Effective bits per quantized weight = 8 × actual serialized tensor bytes / Nq. For simple 3-bit packed q, FP16 scale and 16-bit zero per 128 weights the theoretical group payload is 3.25 bits/weight before padding. Different packers encode zeros differently; actual bytes decide. Also report whole-checkpoint bytes including nonquantized tensors, runtime workspace and peak allocated/reserved VRAM. Fake quantization is not a deployed speed result.

### Core principle
Keep compression format and optimization budget fixed, change only what the quantizer is asked to preserve. A same-format improvement can be deployed using an existing kernel if the exported representation is supported. If no efficient 2/3-bit kernel is supported on the actual GPU, report quality/size and the limitation rather than claim acceleration.

---PAGE---
# 04 | Algorithms: implementation-ready
### Solver A — discrete coordinate refinement (primary clean PTQ route)
Initialize integer codes from GPTQ (or RTN for sanity). Freeze zero points and scales. At each block, cache teacher anchor margins and top-k probabilities; run the current student end-to-end. Compute gradient g of L with respect to dequantized active weights, with all other blocks frozen. Estimate diagonal Gauss–Newton h from Rademacher projections of node and edge residuals, or use empirical squared gradients as an explicitly labeled proxy. For candidate q_i±1, physical step d_i=±s_i, score ΔL_i ≈ g_i d_i + 0.5 h_i d_i². Screen legal moves; take best K per block. Evaluate actual loss on a small independent calibration microbatch, accept only if nonincreasing within numerical tolerance; halve K on rejection. Iterate 1–3 passes. An exact single-coordinate evaluation is expensive; batch disjoint tentative updates, then rollback on failure. Reset gradient estimates after accepted move batches. This is a heuristic search, not a convergence-to-global-optimum guarantee.
Pseudocode:
```
Q = init_gptq(W, bits, group=128)
for sweep in range(2):
    for block in scheduled_blocks:
        g, h = estimate_on_fit(Q, block, paired, ordinary)
        moves = legal_adjacent_codes(Q, block, g, h)
        batch = select_best_negative_scores(moves, K)
        while batch:
            Qtrial = apply_copy(Q, batch)
            if loss(Qtrial, accept_split) <= loss(Q, accept_split) + tol:
                Q = Qtrial; break
            batch = first_half(batch)
        log_attempt_and_acceptance()
return pack(Q)
```
Use a rotating accept subset of fit only; development is never used for move-level acceptance. Initial K = min(4096, 0.001 × block weights), 4 proposals/block/pass, 8–32 pair microbatches. Profile memory before expanding. Re-evaluate the actual full objective after each block. Monotonicity holds only on the actual accepted batch, not globally; evaluate a frozen monitor subset to check drift.

### Solver B — limited quantization-parameter optimization (fallback)
Optimize scales s=softplus(α)+ε with fixed codes using AdamW lr 1e−4–1e−3, 100–500 steps, grad clip 1, blockwise checkpointing; then optionally reassign legal nearest codes once. Alternative STE with float shadow weights is a distinct limited-QAT baseline/variant, not pure PTQ. Match training tokens/steps/FLOPs across objectives. Use teacher frozen, no inference adapter. Ablate code-only, scale-only and code+scale. If solver A is unworkable, solver B may proceed only with explicit method classification and EfficientQAT controls.

### Complexity
For B active weights, M calibration endpoints, E sparse edges, cost of the edge objective after logits is O(E) for scalar margins; no dense J or L. Forward/backward cost dominates, approximate O(M × model forward/backward) per refinement pass with microbatching. Store O(B) gradient/proxy arrays plus codes, optimizer and activations. Avoid caching full vocabulary logits: top-k 64 + residual bucket, exact candidate margins and sampled reference positions; compare exact KL on small batches. Record total teacher/student token evaluations and GPU time.

---PAGE---
# 05 | Data engine: intervention graph
### Data generation contract
Generate pairs from deterministic programmatic worlds with machine-checkable truth, not benchmark test examples. Four core families: (F1) relational lookup with a changed entity/attribute; (F2) boolean or rule entailment where one premise flips the answer; (F3) integer arithmetic/comparison with a single operand changed; (F4) compositional variable bindings or short state transitions. For every world create a relevant edit (should change correct label) and nuisance edit (same correct label). Use a common response format e.g. Answer: A/B, balance answer orientation, randomly permute label mapping, avoid answer leakage. Add paraphrase edges as a separate nuisance class; retain exact pair provenance. Natural text C from a pinned C4 subset or WikiText training split, not final evaluation documents. Initial sequence length ≤512, later 1–2k for distractors.
Each row schema: world_id, family, template_id, seed, split, node_id, edge_id, edit_type, x_minus, x_plus, candidate_a, candidate_b, label_minus, label_plus, edit_span, checker_hash, token_count, teacher_m_minus, teacher_m_plus, teacher_correct, source_revision. Store graph.jsonl and manifest.json with SHA256. Group split by latent world AND template family; hold out generator primitives/operation compositions, not merely random text rows.

### Split sizes (initial targets, adjust before experiment freeze)
Fit: 2,048 pairs across F1–F4; development: 512 new worlds with disjoint templates; in-domain held-out: 2,000 pairs; OOD: 2,000 pairs from withheld templates/operations and independently authored generators. Nuisance/relevant edges 1:1 where possible. Ordinary text: 128×512 fit tokens initially (65,536); dev 32×512; expand equally for controls if needed. Seeds 17, 29, 43 for generator/calibration sampling. Dedup normalized prompts and world structures; enforce no split-crossing node, template or world. Record realized token counts and pair counts after tokenizer filtering. The two endpoints can have different lengths: compare only candidate scores at the specified final answer position, not token-aligned hidden arrays unless alignment is validated.

### Teacher filter and evaluation denominator
Use teacher-correct, opposite-sign endpoints for the primary relevant-edge preservation subset, with threshold |m|≥0.5 at both endpoints (fixed before evaluation). Report coverage and scores on ALL pairs too, including teacher-wrong and ambiguous cases. On nuisance edges require correct label unchanged; separate teacher consistency from objective ground truth. Filter on teacher only, never student outcomes. Report per-family coverage and exact counts. For label tokenization, ensure the two labels correspond to single tokens under the actual prefix; reject or use a predeclared multi-token scoring path.

### Strong controls
Use identical endpoints in pointwise KL/anchor training, shuffled edges within family/margin strata, independently resampled endpoints with matching marginal distribution, nuisance-only edges, relevant-only edges, random token edits and conventional natural-text calibration. Matched-data control is indispensable: gains from seeing more structured examples are not evidence of the CDQ loss. Generate held-out natural-language variants independently and manually audit 100 randomly selected pairs before final freeze.

---PAGE---
# 06 | Prior art and novelty audit
This is a targeted public literature sweep, not a completed systematic review or source-code reproduction. Sources checked via public abstracts/indexed descriptions on 11/12/2026. Agent must retrieve full papers and reproduce the closest objectives before claiming novelty. In particular, derivative matching is established prior art; a finite-difference loss alone is not novel.

[1] GPTQ, ICLR 2023: local second-order weight quantization; initializer and matched-format control. https://arxiv.org/abs/2210.17323
[2] OmniQuant, ICLR 2024: learnable quantization calibration, strong parameter-optimization control. https://arxiv.org/abs/2308.13137
[3] QuIP, NeurIPS 2023: low-bit quantization with theoretical guarantees; different source of theory. https://arxiv.org/abs/2307.13304
[4] EfficientQAT, ACL 2025: efficient low-bit QAT; mandatory if using learned scales/STE. https://aclanthology.org/2025.acl-long.498/
[5] QDPO, ACL 2024: quantization-aware preference alignment, token flips; closest LLM behavioral control. It aligns preferred responses rather than explicitly pairing edited input worlds; verify full formulation and overlaps. https://aclanthology.org/2024.acl-long.612/
[6] PD-Quant, CVPR 2023: output prediction discrepancy for PTQ; pointwise output matching is not new. https://mlanthology.org/cvpr/2023/liu2023cvpr-pdquant/
[7] Enhancing Post-training Quantization Calibration through Contrastive Learning, CVPR 2024: contrastive PTQ calibration exists; includes FP/quantized representation contrasts; build a matched contrastive control. https://ieeexplore.ieee.org/document/10657773
[8] Knowledge Transfer with Jacobian Matching, ICML 2018: matches derivatives, closely related conceptual prior art. https://proceedings.mlr.press/v80/srinivas18a.html
[9] LFQ, ICML 2026: logit-aware final-block quantization; compare same logit objective without edit edges. https://proceedings.mlr.press/v306/lee26bi.html
[10] G²PTQ, 2026 preprint: gradient compensation for PTQ; solver itself cannot be claimed novel based on gradients alone. https://arxiv.org/abs/2609.31009
[11] Why Does Post-Training Quantization Work?, 2026 preprint: reports suppressed hidden-state error accumulation in pretrained networks; alternative mechanistic account to investigate. https://arxiv.org/abs/2609.11716
[12] Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models, EMNLP Findings 2026: targeted preservation, competing calibration perspective. https://aclanthology.org/2026.findings-emnlp.670/
[13] Compressed Causal Reasoning, 2025 preprint: quantization effects on causal reasoning; related diagnosis, no claim of novelty for evaluating counterfactuals in general. https://arxiv.org/abs/2512.13725
[14] Cross-Layer Error Compensation and Finite-Sample Feature-Statistics Matching, 2026 preprint: global propagation and feature statistics; alternative to response geometry. https://arxiv.org/abs/2607.14630

---PAGE---
# 07 | Novelty gate and alternative paths
### What is and is not claimed
Candidate novelty is the joint combination of a falsifiable covariance mechanism, controlled intervention graphs, anchor-aware graph distortion and same-format discrete optimization, together with out-of-distribution evidence. Do not claim invention of graph Laplacians, finite differences, counterfactual evaluation, logit distillation, QAT, or coordinate descent. Search citations of [5], [7], [8], [12], [13], plus semantic sensitivity, perturbation-aware QAT, relational knowledge distillation, contrastive compression, Sobolev distillation, counterfactual robustness. Record query, date, retrieved title/DOI, relevant section/equation, code location and precise distinction. If a prior method is equivalent, reproduce it and seek a genuinely different mechanism; do not rename it.

### Five prioritized technical paths (one primary, others conditional)
A. Graph-guided discrete CDQ: proposed core method. Strongest deployment story because bit layout unchanged. Risk: gradient search fails at W2 or gain is just paired augmentation. Test E05–E09.
B. Curvature-aware CDQ: use JᵀLJ sketch and block-level legal code swaps, not a full Hessian. Test with randomized vs true edge directions. Only retain if actual loss decrease and held-out gain beat first-order solver per GPU-hour.
C. Anchor/contrast split rate allocation: estimate marginal gain in anchor and contrast losses for each layer/group as precision changes. Solve multiple-choice knapsack under actual serialized bytes; compare pointwise-only sensitivity and Fisher-based allocation. Different format may reduce hardware feasibility, so conditional fallback only.
D. Worst-group differential calibration: optimize CVaR across edit families or mean plus max group loss. Risk: small groups noisy, overfitting. Use independent group holdout and equal compute. Prioritize only if average CDQ improves but worst-family collapses.
E. Discovery-only quantization response atlas: quantify covariance, margin and failure across existing quantizers, distinguish model architecture, bitwidth and edit type. If method fails but reproducible phenomenon is substantial, pursue a rigorous scientific analysis; do not assume it alone is NeurIPS-ready.

### Research idea bank — screening, not a list of unrelated papers
Explore only if an experiment can distinguish a mechanism: (1) signed covariance vs RMS; (2) relevant vs nuisance edges; (3) margin quantiles; (4) teacher confidence stratification; (5) candidate label permutation; (6) controlled distractor length; (7) held-out template composition; (8) reverse edit orientation; (9) degree-normalized graph; (10) multi-hop graph path consistency; (11) graph spectral modes; (12) disconnected anchor failure; (13) cross-layer perturbation localization; (14) sparse block restoration; (15) equal-KL matching; (16) shuffled-edge placebo; (17) random-direction Jacobian control; (18) finite edit vs infinitesimal Jacobian; (19) local linearization residual; (20) code move trust region; (21) code-only vs scales; (22) mixed bit budgets; (23) tail CVaR; (24) teacher wrong subset; (25) teacher uncertainty drift; (26) prompt language transfer; (27) natural contrast pairs; (28) instruction vs base model; (29) reasoning sequence branch consistency; (30) runtime parity. Each belongs to the same central research question; no arbitrary sweep. E01–E23 below prioritize tests with decision value.

---PAGE---
# 08 | Experiment common protocol
### Models and benchmarks
M0: Qwen2.5-0.5B-Instruct, smoke only. M1: Qwen2.5-1.5B-Instruct (screen), M2: Qwen2.5-7B-Instruct (scale). M3: Llama-3.2-3B-Instruct (second family), M4: Meta-Llama-3.1-8B-Instruct (scale, license/access prerequisite), M5: Mistral-7B-Instruct-v0.3 (holdout family if accessible). Pin exact HF repo and commit, tokenizer, model license; if gated or missing, replace before experiments with a documented public comparable model. The selection is illustrative, not a claim these are latest or best. Same checkpoint across all methods in a model cell. Avoid custom model code if not required.
Baseline families: BF16 reference, RTN, GPTQ, AWQ (where supported), OmniQuant, EfficientQAT, QuIP# or AQLM at comparable actual bit budget if compatible. Use official configs, no deliberately weak defaults; record unsupported configurations, never silently emulate and call official. Critical causal comparison: same initialization, graph nodes, training token budget and solver, λD=0 vs λD>0, plus shuffled pairing, pointwise margin loss and Jacobian matching. External benchmark suggestions: WikiText-2 test PPL; ARC-Challenge, HellaSwag, PIQA, WinoGrande, MMLU (selected fixed protocol); GSM8K exact match with fixed prompts; optionally independently authored reasoning pairs. Use lm-eval-harness pinned version and standardized shot counts; report teacher and quantized outcomes and exact denominator. Keep final tasks out of fit/dev selection.

### Primary measures
DNR = sqrt(mean δ²) / max(sqrt(mean Dθ²),1e−8); also raw differential RMSE and family macro average. Pair sign retention: fraction of eligible pairs where both student endpoint signs match teacher. Contrast direction retention: sign(Dq)=sign(Dθ), ties failure. Correct pair rate: both answers correct against checker. Nuisance violation: correct label change where checker unchanged, and absolute margin drift separately. Report pointwise KL, margin RMSE, teacher-correct recovery, all-pair accuracy, ordinary PPL, task macro accuracy. Stratify by teacher margin, edit family, length, bitwidth and seed. Use a fixed PPL tokenizer/chunking policy. Paired bootstrap cluster by world_id (10,000 resamples), across model cells report per-cell CI and macro; seeds are calibration replicates, not independent prompts. Holm adjust secondary confirmatory tests. Explicitly report absolute changes and 95% CIs, not just relative gains.

### Cost discipline
Use one GPU per job by default; bf16 inference for 0.5–8B fits in principle in 96 GB but gradients and optimizer states may not. Start microbatch 1–4 with gradient checkpointing, freeze all but current block, track peak VRAM. OOM handling: reduce batch/sequence length equally across arms; if still OOM mark blocked. Estimates below are scheduling placeholders, not measured runtimes. Benchmark elapsed, energy if instrumented, and true GPU type. Never use multiple accounts to evade quotas or platform terms; use approved allocated resources.

---PAGE---
# 09 | Wave 1 — mechanism and feasibility (gated)
Goal: determine whether the phenomenon is real and whether the objective contributes beyond more data. CPU synthetic check and literature gate first; then screened GPU jobs. All paired tests use fit/dev separation described in §05. Default seeds 17,29,43 only for finalists; smoke seed 17. GPU-h ranges are provisional, total across listed arms for each experiment, not per run.

E01 | CPU / 0.1h. Verify covariance identity, anchor bound, graph PSD, offset invariance, analytic finite difference and score gradient. Exhaustively enumerate 2–4 bit toy lattice; compare pointwise vs edge objectives with controls. Pass exact identities to 1e−8 in float64. Save toy_results.json and tests. Dependency none.
E02 | 1–3 GPU-h. M0/BF16, RTN and GPTQ W3, 128 pairs. Verify tokenization, deterministic teacher score, edge sign and pack/unpack equivalence. Gate: finite losses, same codes round-trip, dequant logits within declared tolerance; no duplicate split IDs. Save smoke.json, environment.lock, export checks. Depends E01.
E03 | 10–22 GPU-h. M1 and M3 × GPTQ/RTN/AWQ where compatible × W2/3/4, seed 17. Compare pointwise metrics, DNR and sign rates on dev and held-out mechanism split distinct from final test. Predict meaningful conditional spread at fixed RMSE. Bin by teacher margin and length; regress δ² on endpoint error scale, covariance and edit type, avoid tautological identity as evidence. Save per_world.parquet, plots. Depends E02.
E04 | 4–10 GPU-h. M1/M3 W3. Random matched-RMS code perturbations and pair-shuffled null, block restoration interventions on 4 blocks. Predict edit-sensitive contrast damage not explained by RMS alone. Compare actual recomputed DNR; no claim of internal causality beyond tested intervention. Save block_probe.csv. Depends E03.
E05 | 12–24 GPU-h. M1 W3, GPTQ init, same fit endpoints: pointwise KL+anchor vs CDQ λD=0.1/0.3/1, fixed λM=0, seed17. Optimize Solver A with equal proposal/forward budgets. Select λD on dev Pareto; save configs and acceptance traces. Predict at least one favorable DNR/retention tradeoff. Depends E02 and E03.
E06 | 8–18 GPU-h. M1 W3 best λD, true vs shuffled edges (within family, same endpoint multiset) vs random edits and independent endpoint-only arm; equal token/compute. Predict true edges outperform placebo in held-out structured pair metric. Save pairing_control.json. Depends E05.
E07 | 6–12 GPU-h. M1 W3 code-only vs scale-only and both, λD=0 and selected positive λD, equal time cap. Test whether curvature trust region predicts actual improvement; log rejected proposals and local Taylor error. Decide Solver A/B. Depends E05.
E08 | 8–18 GPU-h. M1/M3 W3 selected solver vs same solver pointwise, seeds 17/29/43 (reuse valid prior runs). Compare dev and dedicated mechanism holdout, paired CIs. Predict consistent gain in two families. Save seed_metrics.csv. Depends E06/E07.
E09 | 4–10 GPU-h. M1/M3 W3, ordinary text PPL and small development external tasks; baseline vs finalist. Check no large generic collapse, pack/unpack, actual bytes. Do not use final test tasks for selection. Depends E08.

---PAGE---
# 10 | Gate 1 and Wave 2 — confirmatory research
### Gate 1 (pre-register before E03)
For the final cross-family scientific gate, require E03 to show a reproducible conditional difference in DNR or pair retention between quantizers beyond pointwise RMSE/margin matching, and E06/E08 show the correct pairing matters. Suggested engineering targets (not known results): ≥10% relative DNR reduction vs matched pointwise arm on mechanism holdout, ≥2 percentage-point paired correctness/retention improvement with positive paired bootstrap CI on the pooled primary endpoint, same direction in both families, ≤2% relative PPL degradation, ≤1 percentage-point generic dev macro drop, exact matched packed bytes. Require no severe worst-family failure (>5 pp drop). If DNR improves but not decision behavior, analyze margin bands and do not call the method successful. If pairing placebo matches CDQ, stop main novelty claim. If teacher eligibility <30% in a family, revise generator on fit/dev and rerun preregistration; never tune final test. If E03 phenomenon absent, stop CDQ rather than expanding GPUs. If only solver fails, one controlled fallback E07 allowed.

### Wave 2 jobs (local release gates; see authoritative job_graph.csv)
E10 | 25–50 GPU-h. M2 W3, matched GPTQ/pointwise/CDQ + shuffled; seeds17/29/43. Test scaling. Same frozen objective and scheduler, only memory-driven microbatch changes. Save full checkpoints and metrics. Local release per job_graph.csv; no global G1 barrier.
E11 | 25–50 GPU-h. M4 or approved replacement, W3 same controls, independent family at scale. Freeze model revision. Depends CG_L; parallel E10.
E12 | 30–65 GPU-h. M1/M3/M2 W2/W4, core controls and selected strong native baselines. Test bitwidth boundary; report incompatible format separately. Local release per job_graph.csv; no global G1 barrier.
E13 | 20–50 GPU-h. Compare EfficientQAT/OmniQuant and QuIP#/AQLM when deployable and same effective budget; matched-compute and official recommended configs both reported. For closest objective implement Jacobian matching with input-embedding directional JVP (same paired endpoints and compute), plus QDPO-style preference alignment where feasible. Log approximation and parity. Depends per-family CG and baseline reproduction plus full literature audit; see graph.
E14 | 8–18 GPU-h. Factorial λA/λD/λM, relevant-only/nuisance-only/combined, same optimizer, selected M1/M3 W3. Test mechanism versus sign-only loss. Use dev for tuning, frozen holdout for confirmatory comparisons only. Local release per job_graph.csv; no global G1 barrier.
E15 | 8–20 GPU-h. Calibration efficiency 256/512/1024/2048 pairs, equal token budget baseline. Plot quality vs actual GPU-h, independent seeds. Local release per job_graph.csv; no global G1 barrier.
E16 | 12–30 GPU-h. Held-out templates/operation compositions, 1–2k tokens with distractors, independently generated natural pairs; one unseen family M5 if feasible. Test teacher coverage and OOD generalization. Depends corresponding E10 or E11; use OOD dev before final freeze.
E17 | 8–20 GPU-h. Mechanistic block restoration and matched-RMS perturbation on M2/M4, measure covariance and margin distribution. Predict robustness of observed association, not universal mechanism. Depends corresponding family scale job; see graph.
E18 | 8–18 GPU-h. If DNR improves but tail fails, compare CVaR (top 20% group loss) vs mean, equal compute, only dev, no post hoc test tuning. Depends E14.

---PAGE---
# 11 | Wave 2 continued — deployment and independent validation
E19 | 12–30 GPU-h. Optional mixed precision only if uniform W3 cannot improve Pareto: per-layer legal b in {2,3,4}, exact byte constrained multiple-choice knapsack using dev marginal loss reductions. Compare pointwise sensitivity, random and uniform allocation. No claim of equal speed when formats differ. Depends E12.
E20 | 10–25 GPU-h. Real packed deployment on target 96 GB GPU. Verify same backend for GPTQ vs CDQ; batch {1,4,8}, context {512,2048,8192} where model supports, output 128 tokens; 5 warmups, 30 timed runs with synchronization. Report TTFT, inter-token latency, tokens/s, peak VRAM and serialized bytes. Keep hardware/driver/compiler fixed, include p50/p95, exclude download time. Fake-quant reference is quality only. Depends corresponding family scale job; see graph.
E21 | 15–35 GPU-h. Frozen final external benchmarks (WikiText-2 PPL, HellaSwag, ARC-C, PIQA, WinoGrande, MMLU, GSM8K). Run teacher, strong matched baseline, CDQ, closest competitor. Report all tasks, exact prompting, scores and CIs; no further tuning. Depends all model-selection jobs + config freeze.
E22 | 8–20 GPU-h. Independent reproduction on clean environment: one small and one scale checkpoint from manifest; compare hash if deterministic, otherwise tolerance and metric CIs. Audit data overlap and random seeds. Depends E21.
E23 | CPU/GPU 2–6h. Construct failure atlas and statistical report: all negative results, covariance and margin plots, edge-level risk tradeoffs, sensitivity to normalization, benchmark regressions, error analysis on 100 fixed samples. Depends E21/E22.

### Dependency map
Event-driven local gates: E02 opens baseline preparation; E03/E06/E07 open dev diagnostics and bitwidth pilots; per-family E08/E09 plus novelty open CG_Q or CG_L and immediately E10 or E11. See job_graph.csv and root ORCHESTRATION.md for all exact AND prerequisites and conditional triggers. Global CG_ALL is required only for final freeze/claim; no blanket Wave 1 barrier. Jobs here are experiment families, not individual scheduled GPU sessions. Split arms into independently resumable jobs (one model × format × method × seed). Count from manifest, not combinatorial spam.

### Estimated compute and 3-week schedule
Wave 1 ranges sum to ~53–117 GPU-h (E02–E09); CPU E01 separate. Wave 2 E10–E23 ranges ~191–437 GPU-h including optional branches and E23 estimate. Total rough range ~244–554 GPU-h, plus contingency 25% ≈ 305–693 GPU-h. These are planning estimates only; profile E02/E05, revise cost and choose fewer experiments if they exceed resource availability. Prioritize core matched comparisons and actual deployment over optional sweeps. If 900 GPU-h/week is available under approved allocation, this plan fits nominally; actual queue time, data transfer, implementation/debugging and per-job limits can dominate. No guarantee of a paper in 3 weeks.
Indicative three-week horizon: begin novelty/CPU/smoke, launch each eligible baseline, diagnostic, family-scale, bitwidth and other validation immediately on local gate pass, then final freeze and independent benchmark/reproduction. No waiting for an entire wave. Actual queue, implementation and gate results determine timeline.

---PAGE---
# 12 | Gate 2 — paper readiness and reviewer defense
### Confirmatory criteria (targets, not findings)
At equal actual bytes and calibration compute, require robust improvement over matched pointwise and the best appropriate external baseline in the primary held-out response metric; suggest ≥10% DNR reduction and ≥2 pp paired retention, with 95% paired CI excluding zero on primary pooled comparison. Verify same direction on ≥2 families and ≥2 bit settings including scale ≥7B; report all cells, even failures. Generic external task macro must not decline beyond 1 pp and PPL relative degradation ≤2% versus matched baseline (predeclared noninferiority margins, use CIs rather than treating point estimates as proof). Actual kernel latency should be comparable (e.g. within 5% median at equal memory/format; report confidence ranges). If only structured synthetic scores improve, restrict claim; if gains do not generalize to independently authored natural pairs, do not claim general semantic robustness. If baseline is stronger, report it; do not discard it or cherry-pick a favorable budget.

### Reviewer objections and concrete responses
Novelty: “This is Jacobian/relational distillation.” Reproduce derivative matching, contrastive PTQ and QDPO controls, match data/compute, show discrete budget and mechanism-specific advantage. If no unique benefit, abandon claim.
Theory: “The identity is trivial.” Agree; do not market it as a deep theorem. Test predictive power across models and failure conditions, show new algorithmic or empirical insight; report bound slack. Explore tighter conditional bounds only if data justify.
Data: “Synthetic labels teach tasks.” Equal endpoints, shuffled edges, held-out operations, natural pairs and ordinary benchmarks; teacher target only, no hidden test training. Check contamination.
Metrics: “DNR optimized directly.” Paired true correctness, sign retention, natural held-out tasks, generic noninferiority; avoid substituting DNR for utility.
Systems: “Same bits but no speedup.” Export actual packed codes and benchmark same kernel; do not claim extra speed relative to same format, only fidelity at fixed format and possible Pareto improvements.
Optimization: “Local search is weak.” Matched gradient and compute, exact toy enumeration, solver controls, failure rates. State whether scale or limited QAT is used.
Generalization: “Works only in one family.” Cross-family, size, bitwidth and held-out edits. Record exceptions, no universal claim.

### Paper structure and mandatory figures
1 Introduction and phenomenon. 2 Related work with closest-method equations. 3 Formal graph response risk and limitations. 4 Discrete CDQ method. 5 Experimental design and results. 6 Mechanism and failure atlas. 7 Deployment, reproducibility, limitations. Figures: matched pointwise error vs differential risk with confidence bands; example pair response and anchor/contrast decomposition; DNR/retention vs actual bits Pareto; true/shuffled/pointwise/Jacobian ablation; OOD and generic score table; runtime/bytes table; failure atlas by margins. Appendix full hyperparameters, seeds, data checker code, detailed negative results, statistical methodology, licenses.

---PAGE---
# 13 | Agent execution manual and reproducibility
### New workspace structure
```
cdq_cleanroom/
  README.md  RESEARCH_STATE.md  PRIOR_ART.md  DECISIONS.md
  configs/{smoke,wave1,wave2}/  manifests/{models,data,jobs}/
  src/cdq/{data,teacher,metrics,quant,solver,pack,eval}/
  tests/{test_graph,test_margin,test_pack,test_split,test_solver}.py
  scripts/{generate_pairs,cache_teacher,run_job,aggregate,freeze}.py
  results/{raw,summary,negative,figures}/  checkpoints/  paper/
```
Do not store access credentials in the handoff. Pin Python, torch, transformers, datasets, baseline commit, GPU driver, harness version. Use isolated virtual environment and lockfile. Record code commit and config hash per run. Store large checkpoints via approved storage with SHA256 and download references, not duplicate copies. No network assumption for job resume.

### Job schema and lifecycle
job_id = hash(model_revision, data_hash, method, bits, group, seed, solver_config, code_commit); store status queued/running/succeeded/failed/blocked, dependencies, device, estimated/actual GPU-h, max VRAM, stdout/stderr paths, last checkpoint and result hash. Atomic writes; lock job claim; retry transient failure once, no automatic rerun of scientifically negative result. Each run emits metrics.json, per_world.parquet, config.yaml, environment.json, timings.json, export_manifest.json, stderr.log and failure_reason if applicable. Track all runs, including failed and negative, in experiment ledger.

### Execution order for first agent session
1. Read this plan and the synthetic reference script. Create empty workspace, git init, write research state with all claims labeled proposed. 2. Conduct full novelty review against [1]–[14] and related work; document exact equivalences and differences. 3. Implement data checker, split and margin tests. 4. Run E01 and E02, report real outputs. 5. Create Wave 1 job manifest with estimate and dependencies. 6. Execute the event-driven graph; issue local gate evidence as each shard completes and immediately release corresponding Wave 2 jobs. 7. Freeze only after full scientific and selection closure; if a gate fails, stop its descendants and allow independent branches to continue. Use one evidence-driven pivot, not unbounded parameter search. 8. For handoff, export code revision, docs, manifest, complete evidence ledger and next commands. Do not invent results or claim completion for jobs not executed.

### State taxonomy
Verified mathematical identity; measured synthetic result; literature-supported report; untested hypothesis; measured LLM result; negative result; blocked experiment. Each claim in paper must cite an artifact ID or literature source. At present no LLM experiment, kernel benchmark or paper novelty certification has been performed. This plan is intentionally independent of unread repository solutions, so their overlap cannot be verified. Do not imply that the user already has these results.

---PAGE---
# Appendix | Executed CPU reference checks
The included toy_reference.py was executed during preparation. This is a synthetic arithmetic demonstration, not evidence that CDQ works on a pretrained LLM. It verifies the covariance and midpoint identities and a sufficient sign-retention condition for 10,000 simulated pairs; it also exhaustively searches a five-dimensional 2-bit scalar lattice (1,024 candidate vectors), using 20 predetermined seeds and independent fit/test draws. No GPU or repository code was used.
common_mode: pointwise MSE 0.655288; differential MSE 0.000000; pair sign retention 0.6139; contrast direction retention 1.0000.
opposite_mode: pointwise MSE 0.655288; differential MSE 2.621153; pair sign retention 0.8029; contrast direction retention 0.8029.
Lattice averages: pointwise MSE 0.319261 → 0.318045; differential MSE 0.141501 → 0.136503; chosen codes differ in 5% of seeds. The objective explicitly trades off pointwise and differential errors; this cannot establish generalization to LLMs or a Pareto gain. The complete per-seed results are in toy_results.json.

### Additional tests required in E01
Test graph PSD and nullspace, logit offset invariance, finite-difference numerical gradient, packing and code legality separately. These are specified but not yet executed. The illustrative script checks only the properties identified above.
Important negative/counterintuitive observation: despite much worse differential MSE, opposite-mode noise has higher endpoint-pair sign retention here, because its sign may sharpen both margins at once. Thus covariance is informative about contrast fidelity, not a universal predictor of correctness. The small exact-lattice benefit appears in only one of twenty seeds; this is weak preliminary evidence of optimizer leverage, not a reason to bypass Gate 1. This result motivates the mandatory anchor, margin and correctness controls.
