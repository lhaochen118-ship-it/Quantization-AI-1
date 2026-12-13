# FQGQ (Branch B, V0.4) — research state (2026-12-13)

| job | gate | status | key evidence |
|---|---|---|---|
| B0-01 prior art | B-G0 | **PASS (NARROWED GO)**, coordinator review requested | metric G = full-model-KL layer Hessian is prior art (YAQA/OAC/GuidedQuant); Fisher-low steering (RSAVQ), input nullspace (Q2N) excluded; gap = curvature-controlled integer selection + value beyond Kron metric |
| B0-02 spec | B-G1 | **PASS** | SPEC.md fqgq-spec-v1; 10/10 unit tests; local bound only (first eval FAIL = checker string bug, preserved) |
| B1-01 synthetic | B-G2 | **FAIL** | G2a FAIL (0/36 nonlinear cells certificate-local; κ_cell 3.3–104 vs ≤0.5) although Spearman r32 ≥ 0.82 in all κ≤1 cells; G2b PASS (coverage 1.000 everywhere, vacuous); G2c FAIL (LCB>0 in 0/14 win cells, mean paired gain −0.72; Kron-G+CD strongest control 13/14) |
| B2-01 0.5B pilot | B-G3 | **PRUNED (not launched)** | blocked by B-G2 FAIL; jobs.py needs selections["B-G2.pass"]; fqgq/llm.py refuses to run |

Conclusion: under PREREG fqgq-prereg-v1 Branch B stops before any GPU use. Defensible descriptive findings (no
novelty claim): (i) the block pull-back metric predicts finite-perturbation output distortion well in toy nets
(Spearman 0.82–0.97 at moderate curvature) and a Kronecker approximation predicts it about as well; (ii) a worst-direction
L-smooth trust-region certificate is conservative (100% coverage) but 1–2 orders of magnitude too loose to be useful,
and using it inside integer selection hurts (no-curvature ablation better in 8/14 win cells); (iii) greedy CD under a
YAQA-style Kronecker metric is near-oracle on tiny blocks.
Thresholds never changed. Artifacts: results/fqgq-b0-01, fqgq-b0-02, fqgq-b1-01 (+ aborted_run1 for audit),
state/evidence/{B0-01,B0-02,B0-02_checker_bug_v0,B1-01,PREREG_FREEZE.sha256,B1-01_code_at_launch.sha256}.json/.sha256.
