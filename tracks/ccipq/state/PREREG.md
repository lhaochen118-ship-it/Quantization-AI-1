# CCIPQ — Branch C preregistration (V0.4)

threshold_version: `ccipq-prereg-v1` · frozen 2026-12-13 before any dev / held-out data run (only smoke seeds 0–99 were
used to check code: exact-MI vs Monte-Carlo agreement and probe fit time). SHA-256 of this file is recorded in
`state/evidence/PREREG.sha256` at freeze time and re-checked by `gates.py`.
Authority: `handoff_v0.4/V04_AGENT_MASTER_PROMPT_THREE_BRANCHES.md`, plan PDF §5–§7, `V04_THREE_BRANCH_TEST_CASES.csv`
(C-T01…C-T16). Where the plan gives a number it is copied verbatim; every other number below is an
*operationalisation* frozen here (marked [op]). No threshold changes after data; a failed gate prunes only Branch C
descendants. Exit code 0 ≠ PASS.

## 0. Hypothesis
H_C: under a fixed total bit budget, allocating precision to minimise the **maximum source-wise normalised predictive
information drop** (four knowledge-source strata) preserves worst-source predictive information better than
average-objective allocations (uniform GPTQ/AWQ, InfoQ-style pooled MI, FidelityQ-style KL calibration, PRISM-style
component allocation), without sacrificing another source or aggregate PPL.

## 1. Gates (plan text, verbatim) and operationalisation
| gate | job | plan PASS condition |
|---|---|---|
| C-G0 | C0-01 | Defensible contribution remains beyond InfoQ/FidelityQ/PRISM; otherwise stop. |
| C-G1 | C0-02 | Source modes are measurable and leak-free; estimator validated on synthetic ground truth; objective/baselines frozen. |
| C-G2 | C1-01 | Rank correlation ≥0.8 with exact source-wise information loss on held-out synthetic cases; calibrated uncertainty and zero leakage. |
| C-G3 | C2-01 | ≥5% reduction in worst-source normalized information loss vs strongest same-bit baseline; aggregate PPL regression ≤1%; no stratum loses >1.5 pp. |
Kill (plan §5): estimator uncalibrated; source labels leak; gains only from majority source; a source materially
harmed; candidate indistinguishable from InfoQ/FidelityQ/PRISM.

### C-G0 [op]
GO / NARROWED / NO-GO memo with citations (`state/evidence/C0-01_novelty_audit.md`). PASS = GO or NARROWED with an
explicit claim boundary; NO-GO stops the branch. Reviewer status NEEDS_REVIEW is attached for the coordinator.

### C-G1 [op] — all must hold
1. Benchmark builds deterministically from pinned inputs (CounterFact parquet sha256
   `e271168e2173195b0c6a5d7cd4083f1c6e2ee1432b57e62e54073cbe823dc64b`) + seeded fictional generator.
2. Leak audit: zero overlap between calib / dev / eval on relation ids (templates), wrapper-template ids, subject
   keys, fictional entity names, counterfactual pair ids and prompt hashes.
3. Measurability (FP Qwen2.5-0.5B-Instruct, CPU, **dev split only**, ≤ 96 prompts per stratum): every stratum's raw
   4-way accuracy has one-sided 95 % Wilson lower bound > 0.25 (chance), and the projected number of teacher-eligible
   pairs in calib ≥ 1024 per stratum and in eval ≥ 32 per stratum. If the model cannot be obtained locally this item
   is BLOCKED (not PASS).
4. Estimator validation on **dev worlds 1000–1011** (onehot probe, n = 2048 per source): (a) lower-bound property —
   cross-fitted I_hat_FP ≤ exact I_FP + 0.02 nats in ≥ 90 % of (world, source) cells; (b) median per-world Spearman
   (ℓ_hat vs exact ℓ, 16 allocations × 4 sources) ≥ 0.80. λ for each probe is selected here (grid {1e-4,1e-3,1e-2},
   minimum mean cross-fitted CE over dev cells at n = 512) and written to `state/selections.json`.
5. Objective, group list, budget, arms and metrics of §4 frozen (this file).

### C-G2 [op] — all must hold (held-out worlds 9000–9035, never run before this freeze)
1. **Rank (plan):** primary probe `onehot`, n = 2048 per source: median over the 36 held-out worlds of the per-world
   Spearman ρ between ℓ_hat_s(a) and exact ℓ_s(a) over the 16 allocations × 4 sources = 64 cells ≥ **0.80**.
2. **Calibrated uncertainty:** (a) coverage of exact D_s(a) by the 90 % paired-bootstrap interval of D_hat_s(a)
   (B = 1000), n = 2048, worlds with γ = 0 (well-specified): coverage ≥ 0.80 (calibration error
   max(0, 0.90 − coverage) ≤ 0.10); (b) false-safe rate ≤ 0.05 at n = 2048 and under the T12 shift: among cells with
   exact ℓ ≥ 0.10, fraction whose 95 % upper bound of ℓ_hat < 0.05.
3. **Zero leakage:** (a) dev and held-out seed sets disjoint; every cross-fitted loss produced by a fold model that
   did not see the example (asserted in code); (b) permutation null (labels permuted within source, FP features,
   n = 2048, 36 × 4 cells): fraction of cells whose 90 % CI lower bound of I_hat > 0 is ≤ 0.10 and mean I_hat ≤ 0.005
   nats; (c) unseen-template shift: probes trained on template levels 0–5 and evaluated on 6–7 keep median ρ ≥ 0.80.
4. **Distinguishability (plan kill "indistinguishable from InfoQ/FidelityQ")**: median over worlds of
   ρ(cand) − ρ(pooled info drop) ≥ 0.10 and ρ(cand) − ρ(pooled fixed-readout KL) ≥ 0.10.
5. **Counterfactual decision falsification (plan kill "worst-source gains not positive / only majority source")**:
   using additive single-group estimates at n = 2048, the minimax allocation a_c must have exact worst-source ℓ no
   larger than the pooled-objective allocation a_p in the median disjoint-regime world (median of W(a_p) − W(a_c) ≥ 0)
   and median W(a_c) ≤ W(uniform-3) over all worlds. Kill if a_c is worse than a_p in the median disjoint world.
Reported (not gated): n = 128 / 512 results; probe capacity (`ord`, `pair` at n = 512); class imbalance and γ slices;
raw-D ranks; accuracy-drop / per-source KL / pooled-PPL proxies (C-T11); source-proportion shift (minority 5 %);
in-sample (non-cross-fitted) canary; sampling variance from 3 replicate draws on worlds 9000–9005.
**C2-01 calibration-pool rule:** n_cal per stratum = smallest n ∈ {512, 2048} whose median ρ ≥ 0.80 (if neither, C-G2
fails anyway).

### C-G3 [op] (prepared, not launched)
strongest same-bit baseline B* = argmin over {gptq_w3, awq_w3, infoq_style, fidelityq_style, prism_style} of eval
worst-source normalised loss W. PASS iff (W(B*) − W(ccipq)) / W(B*) ≥ 0.05 AND WikiText-2 PPL(ccipq) ≤ 1.01 ·
PPL(B*) AND for every stratum acc_s(ccipq) ≥ acc_s(B*) − 1.5 pp AND bytes(ccipq) ≤ bytes(gptq_w3).
INVALID (no verdict) if: our GPTQ-W4 (sym, g128) WikiText-2 PPL differs > 5 % from the official AutoGPTQ checkpoint
`Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int4`, or our AWQ-W4 differs > 5 % from official `Qwen/Qwen2.5-0.5B-Instruct-AWQ`
(standard-library validation, CDQ §8.3 lesson); or any arm's bytes exceed the budget; or eval/calib overlap ≠ 0.
Screen only — no confirmatory claim from 32 pairs per stratum.

## 2. Synthetic protocol (C0-02 / C1-01)
`code/ccipq/synth.py`: G = 6 groups (sizes 1,1,1,3,3,3), K = 8 native levels, C = 4 classes, 4 sources, bits
{2,3,4} ↦ {2,4,8} bins with flip noise {0.10,0.05,0.02}; FP = native, noise-free; budget = size-weighted mean ≤ 3.0
(395 feasible allocations). Regimes disjoint/shared/mixed (held-out: seed index mod 3), γ ∈ {0,1}, class bias
∈ {0,1.5}, source proportions from a fixed list (world seed). Exact I(Y;Zq|S=s) by enumeration (validated vs 4·10^5
Monte Carlo on smoke seed 5: |Δ| ≤ 7e-4 nats). Seed sets: smoke 0–99 (tests), dev 1000–1011, held-out 9000–9035.
Estimator: `code/ccipq/estimator.py`, 5-fold cross-fitting, add-½ marginal, softmax probes `ord` (G scalars),
`onehot` (primary), `pair` (onehot + all pairwise products). Normalised drop ℓ_hat = D_hat / I_hat_FP.
Rank cells: 16 deterministic feasible allocations per world (uniform-3 included). Decision test: 12 single-group
perturbations around uniform-3, additive model, exhaustive argmin over the 395 feasible allocations; ties → smaller
Σ_s, then lexicographic. Pooled objective = probe without S on all sources pooled (proportions π).

## 3. Source-stratified benchmark (C0-02, `code/ccipq/bench.py`)
Strata: **P** parametric closed-book recall (CounterFact prompt, Y = true object); **C** context-only fictional facts
(fictional subject, relation template, object from split-local vocabulary; 2 distractor facts in context);
**X** context–memory conflict (real CounterFact fact, context asserts the counterfactual object, "according to the
passage", Y = context object; paired with the P item of the same fact); **M** 2–3-hop composition over fictional
persons/cities/regions with 2 distractor chains (paired counterfactual = intervened intermediate link).
Every item is a counterfactual pair (P↔X share the fact; C and M pairs differ by one intervened context fact) with 4
candidates; Y = candidate index (order by hash). Scoring contract: candidate continuation log-prob (sum over tokens)
under plain-text prompt; model decision = argmax; model NLL = −log softmax over the 4 sums.
Splits: CounterFact relation ids by SHA-256 rank (namespace `ccipq-v1-rel`) calib 60 % / dev 20 % / eval 20 %;
subjects shared across splits are dropped from the lower-priority split (eval > dev > calib); wrapper templates 8 →
4/2/2; fictional names generated per split with split-specific seeds and checked disjoint.
Eligibility (teacher only, before any quantised arm): a pair is eligible iff the FP teacher is correct on both
prompts. LLM probe (C2+): conditional logit over candidates with shared weights on [sum log-prob, mean log-prob],
ridge λ = 1e-2, per source; probes see only model-derived features (never context-membership, which would leak Y).

## 4. Allocation objective and arms (C2-01, frozen)
Model Qwen2.5-0.5B-Instruct, W3A16 primary, group size 128, asymmetric uint + fp16 scale + b-bit zero per group.
Groups (8): A1–A4 = self_attn {q,k,v,o} of layers 0–5 / 6–11 / 12–17 / 18–23; M1–M4 = mlp {gate,up,down} same
quarters. Bits {2,3,4}. Budget: exact bytes of quantised linears ≤ bytes(uniform W3); embeddings / norms / biases
FP16, identical across arms and reported.
Sensitivity: single-group swaps around uniform-W3 GPTQ using weights from uniform-W2/W4 GPTQ runs; additive model;
exhaustive search over 3^8 = 6561 allocations. Final arms are re-quantised sequentially with GPTQ at their own
allocation. Calibration budget identical for all arms: 128 × 2048-token C4 sequences for GPTQ/AWQ Hessians +
the same source-stratified calib pool (n_cal per stratum, eligible pairs) for allocation scoring.
Arms: `gptq_w3` (uniform, reimpl); `awq_w3` (uniform, reimpl: scale + clip search, o_proj skipped under GQA);
`infoq_style` (pooled, S-blind normalised info drop, additive, minimise sum — InfoQ-inspired, not official);
`fidelityq_style` (uniform W3 GPTQ, Hessians from top-128 of 512 C4 sequences ranked by 99th-pct token
KL(FP‖RTN-W3) — KIC-inspired; IAC codebook not reproduced); `prism_style` (attention groups 4-bit, MLP 3-bit except
the fewest MLP groups at 2-bit needed for the budget, chosen by smallest pooled score — PRISM-inspired component
prior); `ccipq` (argmin max_s ℓ_hat_s, ties → smaller Σ_s, fewer bytes, lexicographic). FP reference and
validation arms `gptq_w4_sym`, `awq_w4`, `official_gptq_int4`, `official_awq_int4` are reported, not candidates.
Eval: 32 eligible pairs (64 prompts) per stratum from the eval split, one seed (17); WikiText-2 test PPL, 2048-token
windows. Ablations (C3): no conditional term (= infoq_style), no minimax (average of ℓ_hat_s), no paired
counterfactuals.

## 5. Change log
- v1 (2026-12-13 06:42Z): initial freeze (sha256 de4b1a2c…2352).
- **v1.1 addendum (2026-12-13, written after C0-02 v1 dev-split measurability, before any C2 / eval-split data;
  thresholds UNCHANGED)** — C0-02 v1 is preserved in `results_superseded/ccipq-c0-02-v1` and
  `state/evidence/C0-02_v1_superseded.json` (C-G1 v1 = FAIL).
  1. *Bug fix (code, not science):* P↔X counterfactual pairs span two strata; v1 grouped pairs within a stratum, so
     pair eligibility for P and X was computed as 0. Eligibility of a P↔X pair = teacher correct on its P prompt
     AND its X prompt. Counting: "32 pairs (64 prompts) per stratum" means 64 prompts per stratum, i.e. 64 eligible
     P↔X pairs (one P + one X prompt each) and 32 eligible C pairs and 32 eligible M pairs; the calib pool has n_cal
     prompts per stratum (n_cal P↔X pairs; n_cal/2 C and M pairs). Measurability projection for P/X uses P↔X pairs.
  2. *Instrument redesign of stratum M (genuine v1 failure: FP acc 0.281, Wilson LB 0.213 ≤ 0.25 on dev):*
     M v1.1 = 2- or 3-hop chains with sentences in chain order, ONE distractor chain (target chain first or second by
     hash), persons drawn from a first-name list split by SHA-256 rank across calib/dev/eval, short coined cities /
     regions; pair = intervened intermediate link; fresh item namespace `ccipq-v1.1-m` for every split. Same
     measurability threshold. This is a Wave-0 design iteration flagged NEEDS_REVIEW for the coordinator; if M v1.1
     also fails, C-G1 = FAIL and Branch C stops before GPU (dropping M would need owner approval).
