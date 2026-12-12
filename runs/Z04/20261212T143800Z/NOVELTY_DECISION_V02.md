# NOVELTY_DECISION_V02: Track-specific novelty boundary and comparison plan (W1-03 / Z04, gate G3)

Date: 2026-12-12 (UTC).

Inputs:
- Z00 `runs/Z00/20261212T142037Z` (G0 PASS; extracted V3.1 snapshot).
- Z01 `runs/Z01/20261212T143204Z` (G1 PASS; `PRIOR_ART_MATRIX.csv`, `closest_work_notes/`, `novelty_gate.json`).
- The three legacy plans in the V3.1 snapshot (`01_CDQ/plan.md`, `02_AKV/plan.md`, `03_REQ/plan.md`) and their `toy_reference.py` / `toy_results.json`.

Machine-readable comparison: `method_comparison.csv`, in long format with one row per (method, axis).

Reading levels follow Z01. Anything marked UNREAD was not opened, and no claim here depends on its content.

## 0. Decision summary

| Track | Decision | Single closest work | Unique mechanism retained (one line) |
|---|---|---|---|
| SOQ | **GO-WITH-REVISION** | InvarExplore (arXiv:2502.06844), equivalent on the MLP-permutation part | One global residual-stream permutation plus per-layer gated-MLP permutations, chosen by a structured joint group-partition objective over all consumer matrices; a bit-exact add-on |
| KCQ | **GO-WITH-REVISION** | llama.cpp k-quant reference quantizer (`ggml-quants.c`), equivalent on the storage contract | Code/scale selection evaluated through a bit-accurate emulator of the native *dot-product* contract, plus a pre-registered test of fake-vs-native ranking reversal |
| CQS | **GO-WITH-REVISION** | Budzinskiy et al., *Numerical stability analysis of LLMs* (arXiv:2503.10251) | A sound, non-asymptotic, instance-specific certificate composed through linear, residual, RMSNorm (denominator-bounded) and softmax-attention blocks, used as a hard filter on candidates |
| CDQ (legacy) | **REVISE** | Relational KD (arXiv:1904.05068) / Jacobian matching (arXiv:1803.00443) as objective family; DRQ (arXiv:2610.11226) as solver | Signed decision-margin *difference* across designed counterfactual input pairs, with an anchor term, under same-format code refinement. The objective and solver are not novel; the pairing design and the phenomenon test are what remain |
| AKV (legacy) | **REVISE** | OptR, *Output-Aware Rotation for INT2 KV* (arXiv:2608.02691) | Per sealed block, same-grid **value-code selection conditioned on already-quantized keys**, fitted on causal anchors to exploit the signed K/V cross term with an unchanged decoder |
| REQ (legacy) | **REVISE** (high retire risk) | *What to Protect When You Quantize a MoE* (arXiv:2612.13752) | Oracle *membership-exchange* labels (fixed k, simplex weights) distilled into an affine router correction. Its learnability is doubtful: the toy student gain is ≈0, and learned gates recover nothing at 4-bit in arXiv:2612.13752 |

No track has an unresolved *obvious* equivalence. The equivalences found are named and removed from each track's claims. The remaining open equivalence risks are listed in §5, each with the experiment that will resolve it.

---

## 1. TC-Z04-01: SOQ equation/code comparison

### 1.1 Transformation set, objective, group-boundary mechanism, inference graph

| | SOQ (narrowed) | InvarExplore | FPTQuant | SpinQuant | OSTQuant | PermuQuant | GPTQ act-order (+TP-aware) | DuQuant |
|---|---|---|---|---|---|---|---|---|
| Transform class | exact permutations only (Π_res global, Π_ffn per layer, attention perms only where they reach group boundaries) | FFN permutation (exact) + scaling (exact for ReLU) + 2×2 rotations (approx.) | pre-RoPE per-pair scaled 2×2 rotations; per-V-head invertible; MLP scaler; residual rotation; online Hadamard; residual scaling | orthogonal R1 (residual), R2 (per-head V/O), online R3/R4 | orthogonal + diagonal scaling | channel permutation between adjacent modules | column-order permutation | block rotations + zigzag permutation |
| Exactness in FP storage | bit-exact (re-indexing; no RMSNorm-gain folding) | exact for permutation | exact in real arithmetic, re-rounded when merged | exact in real arithmetic (gain folded), re-rounded when merged | same | exact | exact | online |
| Search / objective | structured balanced partition / assignment on summed Hessian-weighted group-quant error of **all** consumers of a permuted index set, then calibration-loss acceptance | random reshuffle of 10% of neurons, hill-climb on CE + α·MSE(H, H₀) | local Lp norm, then end-to-end output matching | Cayley SGD on quantized loss | QSUR + KL-Top | second-moment sort + acceptance | Hessian-diagonal order (not group error) | greedy outlier balancing |
| Group-boundary mechanism | explicit; Π_res couples q/k/v/gate/up/(lm_head) groups in **every** layer at once | explicit for `down_proj` only | implicit (outlier shaping) | implicit (flattening) | implicit | explicit (W4A4 DiT) | groups follow act order → `g_idx` | balances blocks |
| Inference graph / metadata | unchanged; no `g_idx` | unchanged | mostly merged; some online ops | R1/R2 merged; R3/R4 online | mostly merged | unchanged (absorbed) | `g_idx` gather, or absorbed (MLP only, TP-aware) | online |
| Verdict vs SOQ | — | **equivalent on Π_ffn** | partial (contains V-head and residual perms) | partial (perm ⊂ O(n)) | partial | partial-strong | partial; mandatory baseline | partial |

### 1.2 Which exact permutations can move group boundaries

The table below assumes weight-only quantization, groups along the input dimension, and group size g.

| Permutation | Matrices whose **input** dim is permuted, so their groups can change | Reaches a group boundary when |
|---|---|---|
| Π_res (residual stream; RMSNorm gains permuted) | q, k, v, gate, up in every layer; lm_head (and embedding if quantized) | always |
| Π_ffn (per layer) | down_proj | always |
| Whole-head GQA-consistent permutation | o_proj | only if g > head_dim |
| Within-V-head permutation (shared across the query heads of the KV group) | o_proj | only if g < head_dim |
| Within-Q/K-head permutation | none (Q/K rows are outputs); also not exact under RoPE except per-pair ops (FPTQuant T_k) | never |

Consequence: for Llama/Qwen-style g = head_dim = 128, **every attention-side permutation in the original SOQ specification is a no-op for group boundaries**. SOQ's real levers are Π_res and Π_ffn. Attention levers only matter for g = 32/64 formats (GGUF k-quant sub-blocks, MX blocks). A01/A02 should test this reachability claim numerically before spending GPU time on attention permutations.

### 1.3 Decision

**GO-WITH-REVISION.**

Withdrawn claims:
- exact MLP permutation search (InvarExplore);
- "permutation changes group membership" (PQF, PermuQuant, DuQuant, survey arXiv:2608.25188);
- attention-side permutation classes (FPTQuant T_v/T_k, SpinQuant R2);
- act-order absorption (TP-aware).

Retained: the coupled Π_res + Π_ffn structured objective as a bit-exact add-on.

Kill at A02 if SOQ fails any of these:
1. (a) beat InvarExplore-style search at equal compute;
2. (b) beat second-moment sorting;
3. (c) add gain on top of GPTQ with act-order;
4. (d) report its effect on top of QuaRot/SpinQuant (possibly ≈0).

---

## 2. TC-Z04-02: KCQ contract/method comparison

| | KCQ (narrowed) | llama.cpp k-quant quantizer | AXE / A2Q | DRQ | Integer Alibi | HAWQ-V3 / Jacob | QServe | fake-quant + activation-quant sim |
|---|---|---|---|---|---|---|---|---|
| Native arithmetic model | full contract (B00 schema): codes and packing, scale dtype/rounding, zero point, dequant order and intermediate precision, activation requant, accumulator, saturation, epilogue | exact **storage** contract; dot product uses Q8_K activations (not modelled in the quantizer) | accumulator width / multi-stage accumulation | float dequant | INT8 GEMM: exact INT32 accumulation, divergence in scaling/rounding | integer-only dyadic | INT8 intermediate dequant | float simulation |
| Emulator parity | required precondition (B02: bit-exact on adversarial vectors and real layers) | is native | guarantee by L1 bound | none | measured kernel-vs-kernel | designed to match | n/a | approximate |
| Code-selection objective | calibration loss computed **through the emulator**; same search under fake-quant as control | weighted LS over 20 candidate scales, codes re-derived under the 6-bit-quantized scales | PTQ/QAT under overflow constraint | worst-case reconstruction, codes only | none | QAT/ILP | design rule | any |
| Verdict | — | equivalent on storage side | equivalent on accumulator field | same refinement mechanism, different arithmetic | effect-size prior | partial | partial | **equivalence-risk control** |

Contribution boundary: KCQ is "not merely an implementation port" only if both of the following hold.
1. The emulator-in-the-loop objective changes which candidates are selected. This must be measured as fake-vs-native ranking disagreement on a pre-declared candidate set.
2. The change cannot be reproduced by ordinary fake-quant that also simulates activation requantization.

Neither building the emulator nor storage-format exactness counts as a contribution.

Effect-size warning: Integer Alibi reports ≤1 bf16 ulp per output for INT8 GPU kernels. A null result at B02 means NO-GO.

**Decision: GO-WITH-REVISION.** Kill at B02 if fake-vs-native ranking agreement is within seed noise, or if the activation-quant-aware fake-quant control reproduces the emulator ranking.

---

## 3. TC-Z04-03: CQS certificate comparison

| | CQS (narrowed) | Budzinskiy et al. 2025 | QEBVerif / zonotopes | Runtime-certified attention | auto_LiRPA on f_q − f | HIGGS linearity theorem | Plain Lipschitz product |
|---|---|---|---|---|---|---|---|
| Assumptions | explicit domain: bounded residual norms, RMS denominator ≥ r_min, bounded logits/values; exact ΔW of the candidate | uniform relative rounding u_q, u_a, u_w, u_r; pre-norm | input box; ReLU FFN | per head, per step, current cache | input box; any graph | expected-case linearisation | global Lipschitz (attention not globally Lipschitz, Kim et al. 2021) |
| Tightness / soundness | sound, all orders; ratio to true error reported; adversarial counterexample search | first-order worst case (O(u²) dropped) | sound (+ complete via MILP) | sound local two-term | sound, tightness unknown here | predictor, not a bound | sound but typically vacuous |
| Compositionality | block-wise closed form, composed over depth with correlated residual terms kept | yes (component analysis + depth) | layer-wise differential | local only | automatic, full graph | additive | multiplicative |
| Use | hard admissibility filter on quantization candidates | understanding numerical stability | verify a property of one QNN | runtime precision fallback | generic verification | data-free quantization, bit allocation | sensitivity / bit allocation |
| Verdict | — | partial (closest) | partial | partial | **unresolved equivalence risk** | the "generic sensitivity" boundary | baseline |

CQS is not merely generic Lipschitz sensitivity or bit allocation, because it does three things none of those does:
- its output is a sound bound on a specific candidate;
- it uses that bound to reject candidates;
- its RMSNorm and attention terms carry explicit domain preconditions, and inputs outside that domain are not certified.

**Decision: GO-WITH-REVISION.** Kill at C02 if either:
- (a) the composed certificate is vacuous on one real block, judged by a pre-declared bound/true-error ratio threshold; or
- (b) auto_LiRPA (CROWN/IBP) on the difference graph is tighter at comparable cost.

---

## 4. TC-Z04-04: Legacy overlap check (CDQ, AKV, REQ)

**Actual V3.1 source (verified in Z00 snapshot).**
- The archive contains **no historical LLM-level source code**.
- The only code is three CPU toy scripts (`01_CDQ/toy_reference.py`, 35 lines; `02_AKV/toy_reference.py`, 57 lines; `03_REQ/toy_reference.py`, 40 lines) and scheduler scripts.
- There are no GPU run manifests, traces or checkpoints.
- Each legacy track is therefore judged on its plan text and its toy only. No legacy LLM result exists to reconcile.

### 4.1 CDQ (counterfactual differential quantization): REVISE

The plan's own novelty claim (§06–07): "joint combination of a falsifiable covariance mechanism, controlled intervention graphs, anchor-aware graph distortion and same-format discrete optimization". The plan already disclaims finite differences, Laplacians, logit distillation, QAT and coordinate descent.

Closest current methods:
- Relational KD: pairwise output relations between different inputs. CDQ's L_diff is a signed, scalar-margin special case of this on designed pairs.
- Jacobian matching: CDQ's infinitesimal limit, which the plan concedes.
- Output-aware PTQ: PD-Quant, LFQ, QDPO.
- Contrastive and geometry-preserving PTQ: CAQ (arXiv:2511.07842); token-Gram alignment (arXiv:2512.21651).
- Solver prior art: DRQ, CoreQ, G²PTQ, cross-layer compensation (arXiv:2607.14630).
- Contrastive PTQ calibration, CVPR 2024: **UNREAD** (ieeexplore not reachable).
- BRECQ and QDrop: abstract only. These are block-reconstruction/regularisation controls, not equivalents.

Equivalence verdict: no single method is equivalent. The objective family (pairwise relation and derivative matching) and the solver are both established, so CDQ's novelty rests only on:
- (i) the counterfactual intervention-pair data design;
- (ii) the anchor/contrast decomposition with signed margins;
- (iii) the empirical claim that low-bit PTQ disproportionately corrupts response *contrasts* after controlling for pointwise divergence.

Two works compete with (iii) as explanations: arXiv:2609.11716 (error cancellation; LM-head geometry protects top tokens) and arXiv:2512.13725 (counterfactual accuracy is stable under NF4).

Toy evidence is weak. The lattice toy changes the selected code in only 1 of 20 seeds (5%), and diff-MSE moves from 0.1415 to 0.1365.

Required revisions for L02/L05:
- Add an RKD-style pairwise-relation loss and a JVP Jacobian-matching control at equal data and compute. Jacobian matching is in the plan; RKD is new.
- Compare against DRQ-style code refinement.
- Hold calibration text fixed and hashed (see DPQ).
- Do not claim the solver or the loss form as novel.
- Treat the phenomenon test (L02) as the primary, and possibly the only, contribution.

### 4.2 AKV (coupled K/V error compensation): REVISE

The plan's own novelty claim (§05): "deliberate signed cancellation via causal conditional code selection and a falsifiable generalization mechanism, not the elementary identity or coordinate descent alone". The plan already lists the output-aware threats.

Closest current methods:
- OptR (arXiv:2608.02691): decomposes the post-W_O error into K- and V-induced terms and learns per-head rotations through the full INT2 path.
- AATC (arXiv:2608.14191): assumes additive K/V distortion under white noise, i.e. the cross term is zero in expectation. That is the opposite of AKV's premise.
- Argus (arXiv:2611.10511): offline joint fit of K/V codebooks against the projected attention output, plus Fisher-guided anchors.
- KVLinC (arXiv:2510.05373): linear adapters compensating key error. This adds inference ops.
- Runtime-certified attention: two-term bound.
- arXiv:2605.08114: observes K/V cancellation.
- Baselines: KIVI, KVQuant, CQ, GEAR, QJL, ZipCache.

Equivalence verdict: no equivalent found. None of these selects V codes on a fixed grid *conditioned on the realised quantized keys* using causal anchors. The decomposition, the output-aware objective and joint K/V calibration are all prior art.

**Unresolved:** the NeurIPS 2026 paper "KV Cache Compression via Attention Output Distortion Minimization", cited in the V3.1 plan, could not be opened. It must be read before L03 is admitted to Wave 3.

The toy (n = 32, d = 8) shows a 20% held-out MSE reduction against separate fitting, with gains that shrink under query shift.

Required revisions for L03/L06:
- Mandatory comparisons: OptR (or OptR + RTN), Argus where reproducible, AATC allocation, and the plan's same-grid direct joint-output optimization control.
- Charge encoder latency.
- Keep only causal-anchor results as deployable evidence.

### 4.3 REQ (fixed-k MoE expert substitution / oracle-to-router distillation): REVISE, with high retire risk

The plan's own novelty claim (§6): oracle exchange geometry (D_native ≥ D_weight ≥ D_swap) plus distillation of the exchange labels into an affine router correction at fixed k. The plan forbids claiming that routing change itself is novel.

Closest current methods:
- *What to Protect When You Quantize a MoE* (arXiv:2612.13752, partially read):
  - a per-token oracle choosing between routings removes 98.6–99.9% of 4-bit damage;
  - gate retraining against the FP teacher recovers **nothing at 4-bit** and about one third past the 2-bit cliff;
  - label-free selectors reach only 12.2% of the oracle.
- GEMQ: router fine-tuning with CE after expert mixed precision.
- EAC-MoE QESC, EAQuant, VSRAQ: preserve FP routing, i.e. the opposite target.
- *Do MoE Transformers Repair Routing Errors?* (arXiv:2612.12529): later-router changes add 31–44% of damage.
- Training-free halving of experts (arXiv:2609.04575): expert identity matters more than weighting.
- OPERA-MoE and MENDS-MoE: **UNREAD** (aclanthology blocked). The V3.1 plan flags OPERA as already observing output-preserving route changes.

Equivalence verdict:
- The oracle-label distillation target is not found in the work that was read. It is not equivalent to gate retraining (different labels) or to routing-consistency methods (opposite target).
- But the key scientific claims are largely anticipated:
  - "a better routing exists for most damaged tokens" (arXiv:2612.13752's oracle);
  - "learning a router to exploit it is hard": the legacy toy's learned-student gain is 0.000 / 0.000 / 0.002 against an exchange increment of 3–19%, and arXiv:2612.13752's gate retraining recovers nothing at 4-bit.

Required revisions for L04/L07:
- Drop W4 as a primary regime, since prior evidence shows no router leverage there. Focus on W2/W3 past the damage cliff.
- Add gate retraining toward teacher output (the arXiv:2612.13752 / GEMQ style) as the mandatory strongest control.
- Report the D_weight vs D_swap decomposition as measurement, not discovery.
- Read OPERA-MoE before any scale-up.
- **Retire REQ if L04's best bounded estimator captures less than the pre-registered fraction of the oracle exchange gap, or does not beat the gate-retraining control.**

---

## 5. Unresolved items and access limits
1. SOQ:
   - Has a residual-stream permutation search for group-wise weight formats been published under another name? None was found.
   - Does any gain survive after rotations?
2. KCQ:
   - How large is the native-vs-fake discrepancy on the chosen backend?
   - Is the activation-requant equivalence risk real?
   - The backend is not yet chosen (llama.cpp CPU vs Marlin/ExLlama GPU).
3. CQS: auto_LiRPA difference-graph equivalence; vacuity across depth.
4. AKV: the NeurIPS 2026 "Attention Output Distortion Minimization" paper is UNREAD.
5. REQ: OPERA-MoE and MENDS-MoE are UNREAD (aclanthology blocked). GEMQ and arXiv:2612.13752 were only partially read.
6. CDQ: the CVPR 2024 contrastive PTQ calibration paper is UNREAD (IEEE).
7. Other access limits:
   - MixNLQ is UNREAD (neurips.cc blocked).
   - DPQ code was not inspected (GitHub API disabled); only its README was read.
   - The GPTQ act-order code was not opened.

## 6. Consequences for the job graph (track-local; nothing is pruned by Z04 itself)
- A02, B02 and C02 are released under the narrowed specifications and the kill criteria above.
- L02, L03 and L04 are released with the added controls above.
- L03 and L04 also require the respective UNREAD papers to be read before their Wave-3 successors (L06, L07) are admitted.
