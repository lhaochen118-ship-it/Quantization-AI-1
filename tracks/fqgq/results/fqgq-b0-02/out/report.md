# B0-02 — Mathematical specification and estimator contract (gate B-G1): **PASS**
`SPEC.md` (fqgq-spec-v1): Phi_x = R_x z with R_xᵀR_x = F_x frozen at W⁰; J, G = JᵀJ (= Fisher/GN Hessian of KL, not
claimed new); quotient seminorm on R^d/ker J (approximate kernel only locally harmless); local bound
||ΔPhi|| ≤ ||Jδ|| + (L/2)||δ||² on trust region T_ρ under A1 (C²) and A2 (sup ||D²Phi[u,u]|| ≤ L), proof by Taylor
integral remainder; L is ESTIMATED (higher-order power iteration ×1.5), not proven; no global certificate. Sketch:
randomized Nyström r ∈ {8,16,32}, ℓ=r+8, one power iteration, Hutchinson tail; solver: GPTQ init + column-parallel greedy
CD on sqrt(Q)+(L/2)||δ||², ||δ||≤ρ; complexity stated. Unit tests (pytest.txt): 10/10 pass (R identity, GPTQ = Babai
reverse order, Taylor bound exact on linear and quadratic maps, Nyström exact at full rank, G-matvec, CD bookkeeping,
identical bytes, Kronecker fit, bs_fallback hash).
Note: the first gate evaluation returned FAIL because the spec checker searched for the literal string "no global"
(checker bug, not a spec defect); preserved in state/evidence/B0-02_checker_bug_v0.json; checker fixed, no threshold change.
