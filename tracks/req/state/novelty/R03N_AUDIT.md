# R03N: REQ prior-art and novelty audit (preliminary)

- Track / job: REQ / R03N (Type-1 root node). Threshold version: R03N-v1. Reviewer: r03n-audit-agent.
- Date: 2026-12-11 (UTC 17:00). Inputs: `handoff_v3.1/03_REQ/plan.md` (sha256 4f247ea2…d8be) and `handoff_v3.1/gate_evidence_schema.json` (sha256 0c09da9c…602c).
- Clean-room: no other track and no other project repository was read. Sources were public web pages only: arXiv abstract/HTML, ACL Anthology PDF, PMLR, ICML and NeurIPS virtual pages, and the public GitHub repo of GEMQ.
- **Status: this is a preliminary desk audit, not a certification.** Search-engine coverage is incomplete. OpenReview forums were behind a bot check and could not be read. ICLR 2027 submissions and any not-yet-indexed December 2026 preprints may be missing. Repeat this audit before submission and before RFREEZE.

## 1. REQ claim under test (from plan §1–§4)

1. Hold quantized routed-expert codes frozen. For each token, compute a **block-local constrained exchange oracle**: the best k-subset within the top-m router pool, at most j=1 swap from the native quantized route S0, with simplex weights, minimizing ‖V_S a − y_teacher‖²_M.
2. Use the nested decomposition D_native ≥ D_weight ≥ D_swap to split recoverable error into a reweighting part and a membership (exchange) part.
3. **Distill the oracle labels into an affine router correction** r' = r + ΔW h (+Δb). Train with gain-weighted soft CE plus a load KL term, keep k fixed, add no inference-time experts, and fold ΔW into the BF16 router.
4. Claims: (a) the exchange capacity exists beyond reweighting; (b) a cheap router learns it on unseen tokens and beats equally budgeted router baselines; (c) it transfers causally to NLL and tasks at the same k and bytes.

The plan already disclaims "routing change itself is novel". This audit confirms that the disclaimer is necessary.

## 2. Search coverage

I ran about 20 web searches and opened about 30 sources. Query families:
- router calibration or fine-tuning after MoE quantization
- route-aware and routing-preserving MoE quantization (2025–2026)
- oracle routing and oracle-to-router distillation
- expert substitution and swapping
- sparse convex or subset reconstruction of MoE output
- pruning and merging with router recalibration
- cache-aware rerouting at fixed k
- test-time re-routing
- quantization-error-aware gating

Full method sections were read for OPERA-MoE (PDF), VSRAQ, GEMQ (HTML plus official code), Router-KD, "What to Protect" (HTML), EAQuant v3, EAC-MoE, EEP, MoE-Spec, kNN-MoE, BuddyMoE, and ProQuant (PDF, routing section). The remaining works were checked at abstract or landing-page level, as marked in the matrix.

## 3. Equivalence matrix

Overlap scale: **E** = equivalent (kills novelty); **H** = high (a component or observation is already claimed); **M** = medium (shares an ingredient but has a different objective); **L** = low (background only).

| # | Work (citation, link) | Depth read | Objective / what is trained / target | Overlap with REQ | Decisive difference | Required control in REQ |
|---|---|---|---|---|---|---|
| 1 | **GEMQ**, Deng et al., ICML 2026 (PMLR v306, deng26t), arXiv 2605.23078, https://proceedings.mlr.press/v306/deng26t.html ; code https://github.com/jndeng/GEMQ (HEAD 5eb2240) | Full HTML (main text) + code (`gemq/quantize.py::finetune_routers`) | ILP mixed-precision expert bits + **router-only fine-tuning after quantization**. Experts and attention are frozen. The loss is standard LM next-token CE (`model(input_ids=data, labels=data)`), 1 epoch, 128×2048 tokens, AdamW lr 1e-4, wd 1e-4. The paper says FP-router matching is suboptimal, and Table 6 shows the routing-change ratio rising (34.7→38.4%) while PPL falls. | **H**. It already trains the router after expert quantization, at fixed k, **away from FP routing**, and reports beneficial routing change. This is REQ's "plain router fine-tuning" competitor. | Its targets are end-to-end LM CE, not per-token block-local exchange-oracle labels. It has no reweight-versus-membership decomposition, no constrained neighbourhood, no ΔW fold or parity study, and no load term. It also uses mixed precision, not a fixed grid. | **Mandatory.** Run GEMQ-style router-only LM-CE fine-tuning on the identical frozen W3 codes, with matched trainable parameter count (full router, and ΔW of the same rank), tokens, steps and seeds. Report routing-change rate. REQ must beat it on held-out NLL with a CI. |
| 2 | **Router KD**: "Is Retraining-Free Enough? The Necessity of Router Calibration for Efficient MoE Compression", Hyeon & Do, arXiv 2603.02217 (Feb 2026), https://arxiv.org/abs/2603.02217 | Full HTML (method) | **Router-only distillation** (θ_R trained, experts frozen) using token-level KL to the teacher's temperature-softened next-token distribution. The student "learns to route tokens to experts that best reproduce the teacher". Covers pruning, editing and merging (REAP, CFES, MoBE, TD-MoE, HC-SMoE, M-SMoE); quantization is explicitly out of scope. | **H**. Same goal: re-route a compressed MoE at fixed k to reproduce teacher outputs with a router-only update. | Different compression type (structural, not quantization). Its target is a model-output KL, not oracle exchange labels. It has no block-local feasibility geometry. | **Mandatory.** Run a Router-KD arm (teacher next-token KL, router-only, same budget) on the same quantized checkpoint. Also run the plan's block-level direct-output (straight-through) comparator. |
| 3 | **"What to Protect When You Quantize a Mixture of Experts"**, Wei & Liu, arXiv 2612.13752 (v1; the HTML stamp reads 16 Aug 2026, the ID implies Dec 2026; treat the posting date as uncertain), https://arxiv.org/abs/2612.13752 | Full HTML (key sections; the gate-retraining loss is not fully specified) | Measurement paper; it explicitly proposes no training method. Findings: FP-route replay recovers 8–17% below a "damage cliff" and hurts past it. A **per-token oracle choosing the better of FP-replay vs. own routing** removes 98.6–99.9% of damage at shipped depth. **Gate-only retraining "away from the FP router"** recovers about 1/3 of INT2 damage but only 0.5% at INT3. Reported models include DeepSeek-V2-Lite, Qwen3-30B-A3B and Qwen1.5-MoE replication. | **H** (mechanism and observation level). It already makes the "router as compensator" and "adapt away from FP" claims, uses a per-token routing oracle, and fits a gate-retraining baseline. | Its oracle is binary (2 candidate routings: FP or quantized); REQ searches over an exchange neighbourhood with simplex weights against the block teacher output. It has no learned student of its oracle and no decomposition. | **Mandatory.** (i) FP-route-replay arm. (ii) Binary replay oracle versus REQ's exchange oracle on the same tokens. (iii) Placebo: the same router training on the unquantized model. (iv) Report W3 specifically, because that paper finds near-zero router-repair headroom at INT3. This is a direct H1/H2 risk. |
| 4 | **OPERA-MoE**, Lee, Park, Kim, Choi, Findings EMNLP 2026, pp. 47132–47148, https://aclanthology.org/2026.findings-emnlp.2201/ ; ICML 2026 version **SRA-MoE**, https://icml.cc/virtual/2026/75289 (OpenReview H0NoX02erJ, unreadable) | Full PDF (OPERA). SRA abstract only. | GPTQ-integrated **router alignment to the FP (baseline) router**: MSE over the baseline top-3k logits, aggregated only over tokens with RTN Sampled-JSD > τ=1e-4. Notes that many route changes are output-preserving and that injected experts come from near the top-k boundary. Routers stay FP. Alignment acts through the quantized-weight calibration. | **H** for the observation (output-preserving route changes; candidate experts are near the top-k boundary, which supports the top-m pool). **L** for the method, which is teacher-route imitation. | The target is FP routing; REQ's target is oracle substitutions that deliberately differ from FP routing. OPERA masks tokens but never proposes alternative experts. | Teacher-route-imitation arm (uniform RA) plus an OPERA-masked arm, at an equal router budget. Do not claim that "route changes can be benign" is new. Cite OPERA for the boundary-rank statistics. |
| 5 | **MENDS-MoE**, Park, Lee, Kim, EMNLP 2026 main, pp. 46537–46548, https://aclanthology.org/2026.emnlp-main.2041/ (an ICML-2026-workshop version appears as "DREAM-MoE") | Abstract or landing page | Calibration-only objective: the next router's FP decisions supervise quantization of the current block, plus a boundary-aware margin loss that keeps FP ordering. | **M**. Addresses cross-layer routing drift; REQ's progressive student-prefix calibration relates to it. | Its target is FP routing and ordering, with no substitution. | Teacher-route/margin arm. Report next-layer routing drift under REQ (does REQ's ΔW increase downstream drift?). |
| 6 | **VSRAQ**, Park, Lee, Piao, Kim, arXiv 2606.05688 (Jun 2026), https://arxiv.org/abs/2606.05688 | Full HTML (method) | AutoRound block calibration with L = L_recon + λ(L_value + L_struct). Every target comes from the FP router (top-k MSE, sigmoid MSE, rank and margin). Optimizes quantization parameters. | **L/M**. Combines block-output reconstruction with routing. | No target deviates from FP; beneficial reroutes are not considered. | Optional teacher-route arm. Cite it as the routing-consistency family. |
| 7 | **EAQuant**, Fu et al., arXiv 2506.13329 v3 (Feb 2026), https://arxiv.org/abs/2506.13329 ; code https://github.com/darren-fzq1/EAQuant | Full HTML (method) | Smoothing aggregation, router consistency (MSE + top-k KL to FP logits; trains the quantization parameters of the gate), and expert-balanced calibration data. | **L**. | Preserves FP routing. | Teacher-route arm. Use EA-CDB-style balancing if calibration skew matters. |
| 8 | **EAC-MoE**, Chen et al., arXiv 2508.01625 (Aug 2025), https://arxiv.org/abs/2508.01625 | Full HTML (method) | QESC calibrates the routers layer by layer with a TopK-MSE to FP logits, then GPTQ on experts. PESF dynamically skips rarely selected experts per sequence. | **L/M**. Router calibration after the quantized prefix. | Targets are FP logits. PESF reduces the number of experts and does not substitute. | Teacher-route arm. Treat it as a strong routing-preserving baseline if one is runnable. |
| 9 | **MoEQuant**, Chen, Hu et al., ICML 2025 (PMLR v267 chen25aa), https://proceedings.mlr.press/v267/chen25aa.html ; code https://github.com/chenzx921020/MoEQuant | Abstract (method known: EBSS + AGQ) | Expert-balanced self-sampling and affinity-weighted GPTQ. No router target. | **L**. | No routing change. | Matched-calibration PTQ baseline (expert sample counts, calibration cost). |
| 10 | **ProQuant (PoP + RoCo)**, Chen et al., arXiv 2610.30779 (Oct 2026), https://arxiv.org/abs/2610.30779 | PDF routing sections | Global ILP bit allocation plus RMSNorm fine-tuning, with the inverse scale folded into W_router to **preserve FP routing**. It argues that router fine-tuning causes drift and calibration bias. | **L** (opposite philosophy). | It preserves routing. | Optional external baseline. Its calibration-bias critique supports REQ's held-out and OOD checks (R16). |
| 11 | **Route-Consistent Adaptation**, Zhang et al., NeurIPS 2026 poster 149368, https://neurips.cc/virtual/2026/poster/149368 | Landing page only; no full text found | QAT with BF16 routing replay, frozen router, expert-side adapters; load-aware low-rank compensation. | **L**. | Freezes the router to FP routes. | None beyond the replay arm in #3. Mark as not fully audited. |
| 12 | **Do MoE Transformers Repair Routing Errors?**, Haj Ahmed & Bandarkar, arXiv 2612.12529 (8 Dec 2026), https://arxiv.org/abs/2612.12529 | Abstract | Over 1M misroute interventions compared with same-size noise. Finds no evidence of repair; misroutes do slightly more damage than noise. Normalization and the shared expert dampen damage; late layers are most harmful. | **M** (mechanism). | Studies harmful misroutes, not optimized substitutions. | Same-norm random-perturbation control and random equal-rate swap control (already in the plan). Report results by layer depth. |
| 13 | **Detecting a Route Flip Is Easier Than Knowing Whether to Fix It**, P. Gu, arXiv 2608.11212 (Jul 2026), https://arxiv.org/abs/2608.11212 | Abstract | Pre-registered causal study on **OLMoE-1B-7B** under simulated 4-bit **KV-cache** quantization. About 1/3 of damage is route-mediated. Router margins detect flips (AUC 0.77) but **cannot predict whether a flip helps or hurts** (chance level). | **M** (learnability prior). Shows that helpful flips exist and are hard to predict from router statistics. | KV quantization, not weights. Features are router statistics only, with no h-conditioned learned student and no oracle. | Report AUC of REQ's student and of a margin-only baseline for "beneficial swap vs not" on held-out tokens. Cite it as prior negative evidence for H2. |
| 14 | **MoE-Spec**, arXiv 2602.16052 (Feb 2026), https://arxiv.org/abs/2602.16052 | Full HTML (Sec. 3.2–3.3) | Speculative decoding expert budget. The **oracle greedily selects experts to minimize reconstruction error against the unpruned output**. The substitution policy replaces out-of-shortlist experts with in-shortlist alternatives while **keeping exactly k experts**. | **M** (oracle construction and fixed-k substitution). | Different setting (draft-tree verification budget, unquantized). The oracle is an upper bound and is never distilled into a router. | Cite it. Optional comparison: greedy-subset oracle versus REQ's j-swap simplex oracle. |
| 15 | **kNN-MoE (Routing by Analogy)**, Lyu et al., arXiv 2601.02144 v2 (May 2026), https://arxiv.org/abs/2601.02144 | Full HTML (method) | Per-token **optimized router logits** (gradient steps on gold-token NLL) are stored as memory and retrieved and interpolated at inference. Router frozen; no compression. | **M** (oracle routing labels). | Labels are NLL-optimal, not block-reconstruction under quantization. It uses non-parametric retrieval, not distillation, and adds inference retrieval cost. | Cite it. Optional diagnostic: a kNN-retrieval student of REQ labels shows whether the affine-student failure is a capacity problem. |
| 16 | **NAEE (Not All Experts are Equal)**, Lu et al., ACL 2024, arXiv 2402.14800 | Abstract plus a secondary description | Expert pruning by **enumerating expert subsets that minimize layer-output reconstruction** (Frobenius) on calibration data; dynamic skipping reduces k. | **M** (subset-reconstruction geometry). | Static, corpus-level pruning; no per-token exchange and no learned router. Skipping changes k. | Cite it. No control needed beyond the reweight and random-swap arms. |
| 17 | **Reconstruction-Optimized Expert Pruning**, arXiv 2610.27123 (Oct 2026) | Abstract | Differentiable expert-selection variables that keep a subset reconstructing the layer output, plus a weight update. | **L/M**. | Static pruning. | Cite. |
| 18 | **EEP**, Liu et al., arXiv 2407.00945, code https://github.com/imagination-research/EEP | HTML (method) | Gradient-free evolutionary search over a router-mapping matrix W_RM and an expert-merging matrix W_EM, with task accuracy as fitness; k fixed. | **M** (searched router remapping after compression). | Structural pruning and merging with a task-level black-box search; no quantization and no per-token oracle. | Cite. |
| 19 | **MC-SMoE** (ICLR 2024, arXiv 2310.01334); **HC-SMoE** (arXiv 2410.08589); **MoE-Pruner** (arXiv 2410.12013) | Abstracts / secondary | Routing-guided merging; output-clustering merging; router-hinted weight pruning with expert-wise KD. | **L**. | Structural compression. Router handling is mapping or drop, or KD of all parameters. | Background. Router KD (#2) is the stronger representative. |
| 20 | **BuddyMoE**, Wang et al., arXiv 2511.10054; **Cache-conditional experts**, arXiv 2412.00099; **CECAR**, arXiv 2611.20119 | Full HTML (BuddyMoE); abstracts | **Expert substitution at fixed k** for cache misses (co-activation buddies; logit boosting of cached experts). No training and no quantization error objective. | **M** (substitution at fixed k exists as a systems idea). | The objective is memory and latency, not compensating quantization error, and nothing is learned from an oracle. | Cite. Do not claim fixed-k substitution itself is new. |
| 21 | **R2-T2** (arXiv 2502.20395); **Rewiring Experts on the Fly** (arXiv 2510.14853) | Abstract / snippets | Test-time re-routing (neighbourhood gradient or additive logit vectors). R2-T2 reports a large oracle-routing headroom. | **L/M**. | Test-time optimization on uncompressed models, with extra inference compute. | Cite as evidence that oracle-routing headroom exists generally. |
| 22 | **MC-MoE (Mixture Compressor)**, ICLR 2025, arXiv 2410.06270; **MxMoE**, arXiv 2505.05799; **Q-Strata**, EMNLP 2026, arXiv 2608.30564; **QuantMoE-Bench**, arXiv 2406.08155; **RTAQ**, arXiv 2611.37751; **Efficient MoE quantization with generalization guarantees**, arXiv 2604.06515 | Abstracts | Mixed-precision bit allocation (LP/ILP, hierarchical, termination-aware). MC-MoE ODP reduces activated experts dynamically. | **L**. | No routing target. ODP changes k. | Optional external frontier at matched bytes (R12). |
| 23 | **MoQE** (arXiv 2310.02410); **QMoE** (arXiv 2310.16795); **DeepSpeed-MoE** (arXiv 2201.05596) and **"Who Says Elephants Can't Run"** (arXiv 2211.10017); **GPTQ** (2210.17323); **AWQ** (2306.00978) | Abstracts | Expert-weight-only low-bit or sub-1-bit quantization and serving; the router is untouched. | **L**. | — | RTN/GPTQ/AWQ same-grid baselines (already in the plan). |
| 24 | **Training-Free Halving of Activated Experts**, Chen & Yao, arXiv 2609.04575 (Sep 2026) | Abstract | Decouples renormalization gain from k when reducing k. It finds that expert identity matters more than weighting. | **L/M**. | Changes k. REQ fixes k. | Respect native gain (plan §2). Cite its "identity > weighting" finding as a related observation. |

## 4. Verdict

**PASS (preliminary, conditional).** I found no unresolved equivalent method. No public work located in this audit does all of the following:
(a) builds per-token, block-local, constrained expert-exchange oracle targets (best k-subset within a top-m pool, ≤1 swap, simplex weights) against the teacher block output, using frozen quantized experts;
(b) decomposes the recoverable error into reweighting and membership parts;
(c) distills those oracle labels into a foldable affine router correction at fixed k, with no inference-time extra experts.

This novelty is narrow. Several high-overlap works already claim the surrounding observations and baselines:
- **GEMQ**: router-only fine-tuning after quantization, which departs from FP routing and helps.
- **Router KD**: router-only teacher-output distillation that re-routes compressed MoEs.
- **"What to Protect"**: a per-token routing oracle; it finds gate retraining away from FP helps only past a damage cliff and is about 0 at INT3.
- **OPERA/SRA-MoE**: output-preserving route changes, with injected experts near the top-k boundary.
- **Route-flip study 2608.11212**: helpful versus harmful flips are not predictable from router statistics, on OLMoE.

Consequences for claims:
1. Do not claim as new: the existence of benign or beneficial route changes; router-only recalibration after quantization; departing from the FP router; fixed-k expert substitution; oracle routing headroom.
2. The only defensible new claims are: (i) the exchange-versus-reweight decomposition measured on real quantized MoEs, and (ii) oracle-label distillation that beats **equal-budget** GEMQ-style LM-CE router fine-tuning, Router-KD-style output KL, and block-level direct output matching. If REQ does not beat these, the method claim collapses to the existing router-fine-tuning literature (plan §4 kill criterion; "no cosmetic rename").
3. Risk flag for H1/H2: 2612.13752 reports near-zero router-repair headroom at INT3/INT4 and gains only past a damage cliff. W3 may fall in the no-headroom regime for some models, so W2 may be where the effect lives. Pre-register this; do not shift bitwidth post hoc.

Reasons this is conditional and not a certification:
- Not fully audited: SRA-MoE OpenReview (bot-gated), MENDS-MoE full text, the Route-Consistent Adaptation full text (no arXiv found), 2612.12529 full text, the exact gate-retraining loss in 2612.13752, the GEMQ appendix (truncated), and official code for every work except GEMQ.
- None of these is plausibly equivalent from what was read, but a concurrent December 2026 or ICLR 2027 submission could be.
- Re-run this audit (R03N-v2) before RFREEZE and before submission, with OpenReview access.

## 5. Required controls added or confirmed by this audit

All controls use identical frozen W3 codes, the same k, the same bytes, the same calibration tokens, steps, seeds and trainable-parameter count.

1. GEMQ-style router-only LM-CE fine-tuning: full router, plus a rank- and parameter-matched ΔW variant.
2. Router-KD: teacher next-token KL, router-only.
3. Block-level direct teacher-output loss (straight-through or candidate-soft); already in plan step 4.
4. Teacher-route imitation: uniform RA (top-k / top-3k MSE or KL), plus the OPERA output-masked variant. MENDS-style next-router supervision is optional.
5. FP-route replay, plus a per-token binary replay oracle (2612.13752), reported alongside REQ's exchange oracle. Add a placebo: router training on the unquantized model.
6. Same-norm random logit-perturbation and random equal-rate swap controls (2612.12529); shuffled-within-margin-bin oracle labels; reweight-only targets (already in the plan).
7. Report the AUC for predicting a beneficial swap, comparing the REQ student against router-margin-only features (2608.11212).
8. Report the routing-change rate for every arm, plus next-layer routing drift and load max/mean.
9. Optional diagnostics: a greedy-subset reconstruction oracle (MoE-Spec style) and a kNN retrieval student (kNN-MoE style).

## 6. Things to add to plan §6

Plan §6 omitted these works; add them:
- Router KD (2603.02217)
- What-to-Protect (2612.13752)
- Route-flip study (2608.11212)
- SRA-MoE (the ICML 2026 sibling of OPERA)
- Route-Consistent Adaptation (NeurIPS 2026)
- EAC-MoE (2508.01625)
- ProQuant (2610.30779)
- MoE-Spec (2602.16052)
- kNN-MoE (2601.02144)
- BuddyMoE / cache-conditional routing
- EEP (2407.00945)

Plan §6 references verified as existing, with matching titles: GEMQ, OPERA-MoE, MENDS-MoE, MoEQuant, VSRAQ, EAQuant, 2612.12529, 2609.04575, RTAQ 2611.37751.
