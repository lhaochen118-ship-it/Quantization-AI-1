# AGENT MASTER PROMPT — QUANTIZATION RESEARCH V0.4
## Three Independent Branches | Cheap-First | Evidence-Gated

Repository: https://github.com/lhaochen118-ship-it/Quantization-AI-1
Authoritative evidence branch: `claude/hopeful-knuth-68qyvp`
Evidence snapshot: 2026-12-13
Plan version: V0.4

## Mission
Run three independent research branches:
- A — CSGC-KV: selective causal V-code correction on top of a frozen static calibrated KV grid.
- B — FQGQ: Functional Quotient Geometry Quantization, using a pullback metric and finite-radius curvature control.
- C — CCIPQ: Counterfactual Conditional Information-Preservation Quantization, using source-conditioned predictive sufficiency and a worst-source bit-budget objective.

Do not assume any branch succeeds or is novel. Do not promise NeurIPS acceptance. Each branch must independently pass prior-art, theory, cheap falsification, small-model, larger-model and reproduction gates.

## Repository state to preserve
Latest AKV evidence:
- K03_Q and K03_L: negative K/V cross-term structure replicates.
- K17_Q: cancellation survives W_O/GQA projection.
- K05_Q: genuine FAIL; static range calibration NMSE 0.0482 beats coupled AKV 0.0553 by 14.8%.
- K08 novelty audit: substantial combination/obviousness risk for the original AKV claim.
- HANDOFF_STATUS.md §8.4–§8.5 is authoritative; earlier sections are historical.
Never relabel K05_Q as PASS. Never reuse old K05 evaluation documents for fitting, selection or confirmation. CSGC-KV is a new hypothesis with new PREREG and fresh data.

Existing Branch A code to inspect:
- `tracks/akv/code/akv/quant.py`
- `tracks/akv/code/akv/stream.py` (including `_clip` and `seal_block`)
- `tracks/akv/code/akv/solver.py`
- `tracks/akv/code/akv/attn.py`
- `tracks/akv/code/tests/`
Do not overwrite historical code/results. Use an immutable candidate version and clean worktree.

## Independence contract
- No scientific dependencies between A, B and C.
- Shared read-only data loaders, model snapshots, environment images and metric utilities are allowed only if no branch reads another branch's method-selection outputs or test labels.
- Each branch owns code, PREREG, raw data, gates, reports and state.
- A failure never blocks B or C; no branch merge or combined method claim.

## Cheap-first schedule
V0.4 contains 21 jobs and 84 test cases:
- Wave 0: repository/prior-art/theory/data design (6 jobs, CPU only).
- Wave 1: synthetic/estimator falsification (3 jobs, CPU only).
- Wave 2: 0.5B micro-pilots (3 jobs, one small GPU job per branch).
- Wave 3: 1.5B pilots (3 jobs).
- Wave 4: Llama-3.2-3B cross-family replication (3 jobs).
- Wave 5: 7B/8B scaling and systems (3 jobs; stage large assets only after Wave 4 PASS).

Apply the 70% dependency rule: if a job depends ≥70% on another job in the same wave, demote it. This DAG is stricter: all dependencies point to earlier waves, so same-wave dependency is 0%. A failed gate prunes only its own branch descendants.

## Branch A — CSGC-KV
Question: after static per-(layer,head) range calibration, can bounded per-block discrete V-code correction reduce residual post-W_O/GQA error without overfitting?
Objective: minimize `||e0 + A(S * dz)||_F^2 + lambda * ||dz||_2^2` over legal integer moves, fixed move budget, frozen grid and causal fit queries. Accept only on disjoint causal validation; otherwise exact fallback.
Mandatory controls: RTN, static_calib, static_calib+OptR-separate, candidate, shuffled placebo. Same physical bytes.
Primary: 2-bit KV. No extra bit-width until primary PASS.
Kill if static_calib remains stronger, held-out LCB ≤0, fit-only gain, future leakage, >1% PPL/NLL regression, bytes differ or no novelty gap.

## Branch B — FQGQ
Question: can a quantizer exploit approximate functionally-null weight directions while controlling finite-radius nonlinear error?
For selected block W and input x:
`Phi_x(W) = F_x^(1/2) z_theta(x; W)`
`J = d Phi / d vec(W)`, `G = J^T J`
`||delta||_G^2 = delta^T G delta`
If Phi is L-smooth on a trust region:
`||Phi(W+delta)-Phi(W)|| <= ||J delta|| + (L/2)||delta||^2`
This is a local bound under explicit assumptions, not a global guarantee.
Do not claim generic lattice/E8/D4, Hadamard, GPTQ/Babai, Hessian/Fisher or output-aware quantization as new.
Mandatory controls: RTN, GPTQ, AWQ and compatible QuIP#/AQLM/lattice baselines. Label official code vs reimplementation.
Kill if metric prediction fails to track actual output distortion, curvature bound is not conservative or full-model benefit disappears at fixed bytes.

## Branch C — CCIPQ
Question: can a fixed bit budget preserve predictive information across different knowledge-source conditions rather than optimizing only average calibration loss?
Source strata: (1) parametric closed-book recall; (2) context-only fictional facts; (3) context-memory conflict; (4) 2–3-hop evidence composition.
Estimator proxy: `I_hat_s = H(Y|S=s) - CE_probe(Y|Z,S=s)`. This is a cross-fitted variational lower-bound proxy on LLM data, not exact MI. Exact MI is used only on synthetic tasks.
Candidate allocation: minimize the maximum source-wise information drop subject to a fixed total bit budget.
Do not claim generic MI allocation (InfoQ), predictive KL-tail calibration (FidelityQ), source diagnostics (PRISM) or Fisher allocation (FAMPWQ) as new.
Mandatory controls: uniform GPTQ/AWQ, InfoQ-style allocation, FidelityQ-style calibration and PRISM-style component allocation where faithfully reproducible.
Kill if estimator is uncalibrated, leakage exists, worst-source gains are not positive or one source improves only by sacrificing another.

## Shared execution rules
1. Run only exact test cases in the PDF/CSV; no dense Cartesian sweeps.
2. Primary bitwidths: A=2-bit KV; B=W3A16; C=W3A16. W2 is conditional/secondary only after primary PASS.
3. Model ladder: 0.5B screen → 1.5B pilot → 3B cross-family → 7B/8B only after that branch passes.
4. Fresh document/entity/template splits. Hash data, models, tokenizers, code and configs.
5. No test tuning, calibration overlap or future-token information.
6. Exact byte accounting includes scales, zero-points, padding, outliers, residuals, metadata and temporary state.
7. Process exit code 0 is not scientific PASS. Gate evidence must include raw metrics, CIs, hashes, hardware and reviewer rationale.
8. No threshold changes after scientific FAIL. A new hypothesis needs owner approval, new candidate, new PREREG and fresh data.
9. Do not stage 7B/8B assets before Wave 4 PASS.
10. Preserve negative, null, invalid and failed runs.

## Required artifacts per job
`job_manifest.json`, `gate_evidence.json`, `report.md`, raw per-document/per-layer/per-source metrics, stdout/stderr, environment lock, hardware manifest, SHA256 hashes, byte report and resource timings.

## First execution
Run all six Wave 0 root jobs concurrently. Then run the three Wave 1 CPU falsification jobs. Do not launch any GPU job until the relevant branch's prior-art, preregistration and CPU gates pass. Each branch advances independently.
