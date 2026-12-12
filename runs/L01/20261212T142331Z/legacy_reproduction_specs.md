# Legacy reproduction and falsification specs — L01 (W1-07), spec version L01-SPEC-1.0

This document has two parts:

- **Part A** covers reproduction (TC-L01-01..03): what legacy evidence exists and whether it reproduces.
- **Part B** covers TC-L01-04: exactly **one** preregistered, decisive falsification experiment per legacy track. These become the V0.2 Wave-2 jobs:
  - **L02** — CDQ matched-pair vs shuffled-pair
  - **L03** — AKV causal K/V interaction
  - **L04** — REQ oracle-to-learned-router gap

The sha256 of this file is recorded in `gate_evidence.json` as the preregistration hash.

**How the specs are locked:**
- Any change to a spec after Z03/Z04 evidence exists needs a new version (L01-SPEC-1.1 or later) with a written reason.
- No spec may change after any of its quantized arms has been evaluated.
- None of the specs contains a hyperparameter grid. Each spec has exactly one value per hyperparameter.

**Compute these specs target:** Kaggle T4 ×2 (sm75, 2 × 15 GB, **fp16 only, no bf16**), with sessions of about 12 h. They use only pre-staged models and data.

**Runtime figures are estimates.** Every runtime figure below is an **ESTIMATE**: unprofiled, assuming a T4 runs at roughly 20 TFLOPS fp16 effective. These figures are not evidence. Each one must be replaced by measured shard times after the first profiling run.

**Release prerequisites (V0.2 matrix).** L02, L03 and L04 each need:
- L01 L0 PASS,
- Z03 G2 PASS (baseline harness, fp16 determinism, byte audit),
- Z04 G3 PASS (novelty admission KEEP/REVISE for the track).

Z03 and Z04 have **no evidence yet**, so all three jobs are preregistered and currently **not releasable**.

---

## Part A — Reproduction status of legacy evidence (summary; details in LEGACY_EVIDENCE_LEDGER.csv)

**How the reproduction was done:**
- Each `toy_reference.py` was copied to a scratch directory and re-executed with `python -I` (numpy 2.5.3, Python 3.13.18).
- All three `toy_results.json` files reproduce **bitwise**, with identical sha256 values. The outputs are in `repro/`.
- All 36 numeric claims quoted in the V3.1 plans and the V3 PDF match the raw records at the precision quoted (`repro/toy_claim_verification.json`).

**What reproduction does not mean.** Reproduction shows that the arithmetic is deterministic. It does not show that any method works on an LLM. No LLM, GPU, real-trace or MoE number exists for any track.

| Track | Evidence that exists | Label after audit | What is downgraded |
|---|---|---|---|
| CDQ | 5-dim linear-teacher 2-bit lattice (20 seeds); scalar common/opposite-mode study | toy_cpu | The "small lattice benefit" comes from **1 of 20 seeds**. Its seed-bootstrap 95% CI for the diff-MSE delta is [−0.0150, 0.0000], so it is **inconclusive**. The opposite-mode sign-retention result is kept as mixed or negative evidence. |
| AKV | Single synthetic head, 32 tokens, d=8, iid random queries (30 seeds) | **non-causal synthetic diagnostic** | The anchor-split gains (30–41%) are **in-sample, oracle-like** fits. Held-out "20.3% / 23.0% lower than separate" reproduces exactly but is non-causal. Under shifted queries the gain falls to 5.5–10.2%, and separate fitting loses to RTN (13 of 30 seeds at 2-bit correlated). The toy has no direct joint-output control and no byte or encode accounting. |
| REQ | 8 linear experts, k=2, top-4 pool (20 seeds × 3 correlations) | Oracle rows are an **oracle upper bound**; the ridge router row is **learned** | The oracle exchange gain of 14.5–31.8% is **never deployable**. The learned router reaches 0% / 0% / 0.21% (CI [−0.29, +0.75]%), which is **0.66% of the oracle gain at best**. This is a negative transfer result. |

---

## Part B — Preregistered falsification experiments

### Common statistical rules (all three)

**Paired cluster bootstrap.**
- Use 10,000 resamples with seed 12345, and report percentile 95% CIs.
- The cluster unit differs by track:
  - L02: the **world_id**
  - L03: the **sequence**
  - L04: the **document**
- Tokens are never treated as independent units.

**Seeds.**
- The seeds are 17, 29 and 43.
- What each seed controls is stated per spec.
- The decision uses seed-pooled per-cluster means. Every seed is reported separately.

**Multiple primary comparisons.** These are combined as an intersection-union test: every one of them must pass. That is why no multiplicity correction is applied.

**Precision policy (fp16 on T4).**
- Teacher and student both run in fp16, and logits and losses are computed in fp32.
- **Preflight P-fp16:** on 32 fixed sequences, every hidden state must be finite. If any are not, the offending module type (RMSNorm or attention softmax) is upcast to fp32 for **all arms**. This is one fixed policy, decided before any arm runs.

**Failure handling.**
- An infrastructure failure gets 1 retry with an identical config.
- A scientific FAIL is never re-run.
- An ambiguous result follows V0.2 §5: design one diagnostic, then seek approval.

**Outputs.** Each job emits the V0.2 contract outputs:
- `job_manifest.json`
- `gate_evidence.json`
- `report.md`
- raw per-cluster metrics, stdout/stderr, timings
- a physical byte report

---

### L02 — CDQ matched-pair vs shuffled-pair falsification (gate L-CDQ-1)

**Hypothesis.**
- **H1:** the pairing structure of task-relevant contrast pairs carries quantization-relevant signal beyond pointwise fidelity.
- **H0 (falsifier):** true-pair CDQ is no better than the same objective computed on shuffled pairs, or no better than pointwise refinement.

**Model.**
- Primary model: `Qwen/Qwen2.5-0.5B-Instruct` (24 blocks, tied embeddings).
- **One predeclared fallback:** `Qwen/Qwen2.5-1.5B-Instruct`. It is used only if preflight P2 fails. P2 is decided on teacher-only data, before any quantized arm runs.

**Quantization format.**
- W3A16 weight-only, asymmetric, group size 128 along input channels.
- Covers all linear layers in all 24 blocks. Embeddings and lm_head stay fp16.
- Initialised with the Z03 GPTQ harness.
- **Scales and zero-points are frozen. Only integer codes change**, so serialized bytes are identical by construction. This is verified by a byte audit.

**Data.**
- **Generator.** A deterministic programmatic generator with 4 families:
  - F1: relational lookup
  - F2: rule entailment
  - F3: integer comparison
  - F4: variable binding / state
- **Pairs per world.** Each world yields:
  - one **relevant** edit, where the checker label flips (A↔B);
  - one **invariant** edit (paraphrase or irrelevant-name swap), where the label stays the same.
- **Answer format.**
  - Prompts use the model chat template with a fixed system prompt.
  - The answer is "A" or "B" at the first assistant token.
  - Both labels are verified to be single tokens.
  - The label↔meaning mapping is randomised per world.
  - Generation rules and the template list are frozen and hashed into `cdq_pair_dataset_manifest.json` before any quantization.
- **Splits.** Splits are by world **and** template, and no template is shared across splits.
  - Fit: 1,024 pairs (512 relevant, 512 invariant).
  - Dev: 256 pairs. Used only for preflight checks and sanity; **no selection**.
  - Held-out: 1,000 pairs (500 relevant, 500 invariant), from disjoint templates.
- **Ordinary text** for the KL term: wikitext-2-raw-v1 **train**, 64 × 512 tokens.
- **NLL check:** wikitext-2-raw-v1 **validation**, all non-overlapping 512-token windows.

**Arms.** All arms share the same GPTQ init codes, the same fit endpoints, and the same ordinary tokens.

| Arm | Objective | Edges used |
|---|---|---|
| A0 | none (GPTQ init, reference) | — |
| A1 pointwise | L = KL + 0.25·anchor (λD = 0) | none (identical endpoints) |
| **A2 true-pair CDQ** | L = KL + 0.25·anchor + **0.3**·diff (Huber, δ/max(1,\|D_θ\|)) | true edges (relevant + invariant) |
| A3 shuffled-pair | same as A2 | partners shuffled within family × teacher-\|D_θ\| quintile × length tercile (same endpoint multiset, length and margin matched) |
| A4 random-edit (Jacobian-style placebo, **secondary**) | same as A2 | each endpoint paired with a copy that has one random non-answer token substituted |

**Fixed hyperparameters (no grid):** λK = 1, λA = 0.25, λD = 0.3, λM = 0.

**Solver (identical for all arms).**
- V3.1 Solver A: discrete adjacent-code (±1) moves scored by first-order and diagonal Gauss–Newton terms.
- Budget per arm:
  - 2 sweeps over the 24 blocks
  - 4 proposal batches per block per sweep
  - K = min(4096, 0.001 × block weights)
  - 16 pairs + 8 × 512 ordinary tokens per gradient microbatch
- A move is accepted only if the true loss does not increase on a rotating 64-pair accept subset of **fit**.
- The forward/backward count is logged and must match across arms within ±1%.

**Primary metric.**
- On held-out teacher-eligible **relevant** pairs (teacher correct at both endpoints and |m_θ| ≥ 0.5): mean δ², where δ = D_q − D_θ and D = m(x⁺) − m(x⁻), with m = z_A − z_B.
- Define R_ctrl = 1 − meanδ²(A2) / meanδ²(ctrl).

**PASS (all required).**
1. R_A1 ≥ 10% **and** R_A3 ≥ 10%. Both 95% cluster-bootstrap CIs must have a lower bound > 0.
2. Same sign for both comparisons in each of seeds 17, 29 and 43.
3. No task-NLL regression: on wikitext-2 validation, NLL(A2) − NLL(A1) has a 95% CI upper bound ≤ ln(1.02) = 0.0198 nats/token.
4. Held-out pair task accuracy (both endpoints correct against the checker): A2 − A1 has a 95% CI lower bound ≥ −1 pp.
5. Serialized bytes of A0–A4 are identical. Reload outputs match the pre-save outputs.

**Otherwise FAIL.** FAIL retires or redesigns CDQ and prunes L05.

**Reported secondary results (not part of the gate):**
- contrast-direction and pair-sign retention, KL
- the invariant-pair margin drift
- per-family results
- A4 vs A2. If A4 ≥ A2, this is flagged for Z04 and L05 as a novelty threat.

**Seeds.** Seeds 17, 29 and 43 each control:
- the fit-subset sampling (900 of the 1,024 fit pairs);
- the A3 shuffle permutation;
- the accept-subset rotation.

The held-out set is fixed.

**Preflights (BLOCKED, not FAIL, if unmet).**
- **P1:** single-token labels; no duplicate world, template or node IDs across splits.
- **P2:** teacher eligibility ≥ 30% of relevant pairs in at least 3 of the 4 families, **and** ≥ 300 eligible held-out relevant pairs. If this fails on 0.5B, switch to 1.5B once. If 1.5B also fails → BLOCKED (generator revision needed; that would be a new spec version).
- **P3:** A0 reproduces the Z03 GPTQ W3 bytes and outputs.
- **P-fp16:** as in the common rules.

**Stopping rule.**
- Seed 17 runs first, for all arms.
- If the 95% CI upper bound of R_A3 is < 0 → **stop, FAIL** (preregistered futility).
- Otherwise run seeds 29 and 43, then decide once.
- There is no extension, no λ change and no extra arm.

**Runtime.** ESTIMATE: 4–8 T4-hours in total. This assumes about 25 min of refinement per arm-seed (4 refined arms × 3 seeds) plus about 1 h of teacher caching and evaluation. The work can be sharded across both T4s by arm.

---

### L03 — AKV causal K/V interaction test (gate L-AKV-1)

**Hypothesis.**
- **H1:** conditioning the value codes on the error from quantized keys, using only causally available anchor queries, lowers held-out output distortion below the strongest same-budget control.
- **H0:** it does not, or the gain exists only with future (oracle) queries.

**Model.**
- `Qwen/Qwen2.5-0.5B` (base): 24 layers, 14 query heads, 2 KV heads (GQA 7:1), head_dim 64.
- Weights are fp16 and frozen. Only the KV cache is compressed.

**Codec (identical layout for all arms).**
- **2-bit only.**
- K: per-channel asymmetric over sealed blocks of B = 32 tokens, applied to the post-RoPE key.
- V: per-token asymmetric in groups of 32 features.
- Scales and zeros stored in fp16. Residual window R = 128 recent tokens kept in fp16.
- Applies to all 24 layers.
- Exact persistent bytes are computed by formula and **must be identical across arms**.

**Causality rule.**
- A block is sealed once R newer tokens exist.
- **Anchors:** m = 16 query positions, sampled with the seed from the residual window that exists at seal time. Each position contributes all 7 mapped query heads, giving 112 rows per KV head.
- **Target:** the exact attention output for those anchors over the current hybrid cache (earlier blocks already compressed) with this block in fp16.
- **Prohibition:** no query at a position ≥ the evaluated suffix is ever used.
- An audit log asserts, for every block, max(anchor position) < seal time ≤ the first suffix position. Any violation → BLOCKED.

**Data (teacher-forced traces).**
- **In-domain sequences.** wikitext-2-raw-v1 **train**, articles concatenated in order. Non-overlapping windows are drawn with seed 17 at two predeclared context lengths:
  - 48 windows of 2,048-token prefix + 256-token suffix;
  - 24 windows of 8,192 + 256.
- **Query-shift set.** The same prefixes, with the suffix replaced by the first 256 tokens of C4-en **validation** shard 0 documents (the first 72 documents with ≥ 256 tokens).
- **Procedure:**
  1. fp16 prefill of the prefix.
  2. Seal and encode blocks in streaming order.
  3. Run the suffix through the model attending to the compressed prefix cache (the residual stays in fp16).

**Arms (same anchors, same target, and an equal coordinate-evaluation budget of 2 × B × d_v = 4,096 per block per KV head):**

| Arm | Description |
|---|---|
| C1 RTN | round-to-nearest K and V |
| C2 separate output-aware | K codes refined for anchor logit error q·k; V codes refined to target P′V (ignores key-induced error); budget split 50/50 |
| C3 direct joint-output | coordinate moves over K **and** V codes, minimising anchor output error against the target with exact softmax recompute; budget split 50/50 |
| **M coupled-causal (AKV)** | K = RTN (fixed); V codes refined by coordinate descent to the full-precision target Y (cross term exploited) |
| O oracle diagnostic | M with anchors = the 256 suffix queries — **NON-CAUSAL, never deployable, excluded from the gate** |

**Primary metric.**
- Per-sequence mean next-token KL(fp16-full-cache ‖ compressed) over the 256 in-domain suffix tokens.
- The two context sets are pooled, and each sequence is one cluster.
- **The strongest control** is whichever of C1, C2 and C3 has the lowest pooled mean primary metric. This rule is conservative against M.
- R = 1 − KL(M) / KL(strongest control).

**PASS (all required).**
1. R ≥ 5%, with a 95% CI lower bound > 0.
2. The point estimate of R is > 0 separately at 2k **and** at 8k (TC-L03-04).
3. Mechanism consistency: the all-layer mean attention-output relative MSE on suffix queries for M is below that of the strongest control (point estimate).
4. Persistent bytes are identical to C1, and the causality audit shows 0 violations.
5. Acceptable encoding overhead: analytic encoder FLOPs ≤ 25% of model prefill FLOPs per token at 8k. Measured encode wall time and peak workspace are reported (the reference code is unoptimised; serving cost is decided in L06).

**Otherwise FAIL.** FAIL stops AKV and prunes L06.

**Reported results (not part of the gate):**
- the query-shift KL and attention error, plus the degradation relative to in-domain (TC-L03-03);
- the oracle O vs M gap, labelled non-causal;
- the layer-output error and suffix NLL.

**Seeds.**
- Seed 17 sets anchor sampling and coordinate order for all sequences.
- Seeds 29 and 43 are re-run on a fixed 16-sequence subset at 2k. Their R must have the same sign as seed 17, and they are reported.

**Preflights (BLOCKED if unmet).**
- **P1:** the captured fp16 K/V and a re-run of the suffix with an *uncompressed* captured cache reproduce the model's own suffix logits (max abs diff ≤ 1e-2).
- **P2:** the byte formula matches a serialized cache dump.
- **P-fp16:** as in the common rules.

**Stopping rule.**
- The 2k set runs first.
- If R at 2k has a 95% CI upper bound < 0 → **stop, FAIL**.
- Otherwise run the 8k set and decide once.
- There is no bit-width, block-size or anchor-count change.

**Runtime.** ESTIMATE: 3–6 T4-hours. V-coordinate moves are vectorised across the 64 independent feature columns. C2 and C3 key moves need a softmax recompute and are the dominant cost. 8k prefill on fp16 SDPA is a few seconds per sequence.

---

### L04 — REQ oracle-to-learned-router gap test (gate L-REQ-1)

**Hypothesis.**
- **H1:** a cheap, deployable router correction trained on offline oracle expert-exchange labels captures a meaningful fraction of the oracle gain on held-out documents.
- **H0:** learned transfer is negligible, as in the toy (0–0.66% of oracle gain).

**Model.**
- `allenai/OLMoE-1B-7B-0924`: 16 layers, 64 routed experts, top-8. Verify `norm_topk_prob` from config.json in preflight. If it is false, the native gain g = Σ(top-8 weights) is held fixed and the oracle simplex is scaled by g.
- fp16, sharded across both T4s: layers 0–7 on GPU0, 8–15 on GPU1 (about 6.9 GB each).

**Quantization.**
- **Routed expert weights only** (gate/up/down): W3 asymmetric RTN, g128, fp16 scales and zeros.
- Router, attention, norms and embeddings stay fp16.
- Codes are frozen and identical in every arm, and the byte audit is recorded.

**Data (document-level splits, never random tokens).**
- **Train:** 384 docs from C4-en **train** shard 0.
- **Validation:** 64 further docs from the same shard, disjoint from train. Used for estimator selection only.
- **Test in-domain:** 128 docs from C4-en **validation** shard 0.
- **Test domain-shift:** 64 article-aligned 512-token windows from wikitext-2-raw-v1 **validation**.
- **Document handling.** Each doc is truncated to 512 tokens, and only docs with ≥ 512 tokens are used.
- **Traces.**
  - The fp16-teacher and native-quantized-student passes are run once.
  - At every layer, the input h_q is captured for 32 tokens per doc, sampled with seed 17 among positions ≥ 64.
  - **Target:** y = the fp16-expert MoE block output at the same h_q, using the teacher's own routing on h_q. This is block-local fidelity at the actual inputs.

**Oracle (TC-L04-01).**
- **Candidate pool:** the top m = 12 native router logits (k + 4).
- **Supports:** the native top-8 plus all 32 one-swap supports. On each support, the k = 8 weights are solved on the (g-scaled) simplex by projected-gradient QP. KKT residual ≤ 1e-6, cross-checked by exhaustive search on 256 tokens.
- **Error metric:** D = ‖ŷ − y‖² / E_layer‖y‖².
- **Labelling:** the oracle is reported as an **upper bound and is never a method**.

**Candidate recall (TC-L04-02).** On 1,024 test tokens per layer, run an unrestricted one-swap oracle over all 64 experts. Report:
- recall@12, the fraction whose best swap-in expert is in the native top-12;
- the gap between the pool oracle and the unrestricted oracle.

**Estimators (TC-L04-03): exactly three, with fixed hyperparameters.**
- **Shared setup:**
  - Trained per layer on train traces.
  - Target: the oracle soft label over 64 experts (oracle weights on the oracle support, smoothing 0.001).
- **E1 ridge/affine (current baseline).**
  - Δlogits = ΔW·h + b, closed-form ridge on centred log-targets.
  - λ = 0.01·tr(XᵀX)/p.
  - Folds into the router at zero inference cost.
- **E2 router-plus-activation features.**
  - Ridge on [h, sorted native top-12 logits, consecutive logit gaps, ‖h‖].
  - λ as for E1.
  - Extra FLOPs are reported.
- **E3 small nonlinear.**
  - 2-layer MLP (hidden 256, GELU) on [h, 64 native logits] → Δlogits.
  - Cross-entropy to the target, AdamW lr 1e-3, weight decay 1e-4, batch 512, 2,000 steps.
  - Extra parameters and FLOPs are reported.
- **Selection rule (preregistered):** the estimator with the highest validation F is chosen and evaluated **once** on test.

**Controls (TC-L04-04).**
- **No-swap:** native routing on the quantized experts.
- **Random legal swap:** replaces one native top-8 expert with a random candidate from pool ranks 9–12, at the same per-layer swap rate as the selected estimator. Weights are renormalised to g.

**Primary metric (TC-L04-05).** On in-domain test traces, the fraction of oracle gain captured:

  F = Σ_docs,layers,tokens (D_native − D_learned) / Σ (D_native − D_oracle)

The CI comes from a document bootstrap with the ratio recomputed in each resample.

**PASS (all required).**
1. F ≥ 0.25, **and** the 95% CI of F excludes 0.
2. The learned layer gain exceeds the random-swap control gain (95% CI of the difference has a lower bound > 0).
3. Suffix NLL is non-inferior. The selected estimator is deployed at all 16 layers simultaneously. Over positions 256–511 of the in-domain test documents, NLL(learned) − NLL(native quantized) has a 95% CI upper bound ≤ +0.002 nats/token.
4. Active k = 8 is preserved, with no extra expert evaluation at inference, and expert codes and hashes are unchanged.

**Otherwise FAIL.** FAIL retires REQ and prunes L07.

**Reported results (not part of the gate):**
- domain-shift F and NLL
- per-layer F
- the reweight-only vs exchange split of the oracle gain
- the swap rate, expert load max/mean, recall@12
- the oracle gap left uncaptured

**Seeds.**
- Seed 17 sets the trace-token sampling, which is fixed for all seeds.
- Seeds 17, 29 and 43 set E3 initialisation and minibatch order, and the random-swap draw. E1 and E2 are deterministic.
- The decision uses the seed-pooled per-document means. Point estimates of F must be > 0 in 3 of 3 seeds.

**Capacity precondition (preregistered futility).**
- On validation traces, the pooled oracle gain (D_native − D_oracle)/D_native must be ≥ 2%.
- If it is not, **stop, FAIL ("no oracle capacity")**. No estimator is trained.
- There is no rescue (V3.1 R18/R19 are not part of V0.2).

**Preflights (BLOCKED if unmet).**
- **P1:** hooked fp16 MoE block output equals the module output (relative error ≤ 1e-3), and native routes are identical except for ties.
- **P2:** fp16 suffix NLL on 16 docs is finite, and P-fp16 holds.
- **P3:** both shards fit, with peak memory ≤ 14 GB per GPU.

**Runtime.** ESTIMATE: 4–8 hours on T4 × 2. The main costs are:
- about 20 expert FFN evaluations per sampled token-layer (8 for the teacher, 12 quantized candidates) over about 20k tokens × 16 layers;
- 2 full passes over 640 docs (teacher and native student);
- 3 deployment passes over 192 test docs.

Estimator training takes minutes.

---

## Why each test is decisive and minimal

- **L02.** The only contrast that separates "pairing structure matters" from "more structured calibration data" is true vs shuffled vs pointwise, run on the same endpoints, codes and budget. The test uses one model, one bit-width and one λ.
- **L03.** Causal anchors with matched-byte controls, including the strongest direct joint-output control, directly test the AKV claim that survives the toy's non-causal caveat. The test uses one bit-width and one block/residual setting.
- **L04.** The toy's weak point is learnability, not capacity. The test measures the captured fraction F on held-out documents with three bounded estimators and one selection rule. Capacity is checked first so that F is meaningful.
