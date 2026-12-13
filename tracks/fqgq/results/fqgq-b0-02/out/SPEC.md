# B0-02 — FQGQ mathematical specification and estimator contract (B-T05..B-T08)

spec_version: fqgq-spec-v1 (2026-12-13). Implemented in `tracks/fqgq/code/fqgq/{geometry,solvers,quant}.py`.
This is a **local** theory under explicit assumptions. Nothing here is a global or worst-case guarantee.

## 1. Functional map (B-T05)
Block `W_b ∈ R^{d_out×d_in}` (one nn.Linear weight), `d = d_out·d_in`, `w = vec(W_b)` (row-major).
For an input position `x` (a token position with its full left context; synthetic: one input vector) the model emits
logits `z_θ(x; W_b) ∈ R^V`. At the full-precision point `W⁰` let `p_x = softmax(z_θ(x; W⁰))`.

- Fisher of the categorical output w.r.t. logits: `F_x = diag(p_x) − p_x p_xᵀ` (PSD, rank ≤ V−1; `1` is in its kernel).
- Square-root factor used everywhere: `R_x = diag(√p_x)(I − 1 p_xᵀ)`; `R_xᵀ R_x = F_x` (exact identity; unit-tested).
- **Phi_x(W_b) = R_x z_θ(x; W_b)** with `R_x` **frozen at W⁰** (so Phi is exactly as smooth as z).
- Stack over N calibration positions and scale: `Phi(W_b) = N^{-1/2} [Phi_{x_1}; …; Phi_{x_N}] ∈ R^{N·V'}`.
- `J = ∂Phi/∂w ∈ R^{N V' × d}`, `G = JᵀJ = N^{-1} Σ_x J_{z,x}ᵀ F_x J_{z,x}` = Gauss–Newton/Fisher Hessian of the
  mean KL(p_{W⁰} || p_W) at W⁰ (KL = ½ δᵀGδ + O(||δ||³)). This object is the same as YAQA's full-model-KL layer Hessian
  (B0-01 exclusion 6); FQGQ does not claim it.
- **Logit support.** Synthetic: all V = k classes. LLM: `S_x` = top-K tokens of p_x (K = 256) plus one lumped tail
  category with logit `logsumexp_{j∉S_x} z_j`; V' = K+1. The coarsened Fisher is a PSD lower bound of the full one
  (data processing) and is exact for the coarsened distribution.
- **Target layers (Wave 2).** Qwen2.5-0.5B (24 layers): `layers.2.self_attn.o_proj`, `layers.2.mlp.down_proj`,
  `layers.21.self_attn.o_proj`, `layers.21.mlp.down_proj` (early/late × attention/MLP), one block quantized at a time.
- Tensor shapes (0.5B): o_proj 896×896 (d = 802,816); down_proj 896×4864 (d = 4,358,144); N = 16 docs × 512 tokens.

## 2. Quotient decomposition (B-T06)
`G = V Λ Vᵀ`. Numerical row-space `R_tol = span{v_i : λ_i > tol·λ_max}`, approximate kernel `K_tol = R_tolᵀ⊥`,
tol = 1e-6 (synthetic, exact G). With a rank-r sketch the captured subspace is `span(Û_r)`; the un-sketched tail is
modelled by a layer-local prior (§4). Quotient seminorm `||δ||_G² = δᵀGδ = ||Jδ||²`, a norm on `R^d / ker J`.
**Approximate kernel directions are only locally harmless**: `ker J(W⁰) ≠ ker J(W⁰+δ)`; their finite-radius effect is
exactly the curvature remainder of §3. Basis covariance: for invertible input map A (`x' = Ax`, `W' = W A⁻¹`) and
hidden map B where the function is preserved, `δ' = δA⁻¹` (resp. `Bδ`) has `||δ'||_{G'} = ||δ||_G` (tested in B-T11);
the integer grid is axis-aligned and therefore **not** basis-invariant (reported, not hidden).

## 3. Curvature remainder (B-T07)
Assumptions on the trust region `T_ρ = {W : ||W − W⁰||_F ≤ ρ}`:
- A1: z_θ(x; ·) is C² on T_ρ for every calibration x (true for linear/quadratic/tanh/softmax/SiLU/RMSNorm with ε>0).
- A2: `sup_{W∈T_ρ, ||u||=1} ||D²Phi(W)[u,u]|| ≤ L`.
Claim: for `||δ||_F ≤ ρ`, `Phi(W⁰+δ) − Phi(W⁰) − Jδ = ∫₀¹(1−t) D²Phi(W⁰+tδ)[δ,δ] dt`, hence
**`||Phi(W⁰+δ) − Phi(W⁰)|| ≤ ||Jδ|| + (L/2)||δ||²`** and also `≥ ||Jδ|| − (L/2)||δ||²`.
Proof: Taylor's theorem with integral remainder along the segment (contained in T_ρ by convexity), triangle inequality,
`∫₀¹(1−t)dt = ½`. Only the diagonal `[δ,δ]` of D² is needed, so A2 over unit u suffices.
- Local-validity ratio `κ(δ) = (L/2)||δ||² / ||Jδ||`. Linear prediction is certified-accurate when κ ≪ 1; when κ ≥ 1 the
  certificate cannot even bound the sign of the error → method must abstain/fall back (B-G2 diagnostic).
- **L is estimated, not proven** (contract §5). Under-estimation is the main failure case; coverage is measured.
- Other failure cases (documented, measured where possible): δ outside T_ρ (e.g. W2 residuals); the bound is on Phi
  with R frozen at W⁰, not on KL at finite radius; calibration→held-out shift of G; directions null at W⁰ that turn
  sensitive at finite radius; sketch truncation of G; clipping of codes.

## 4. Sketch / solver contract (B-T08)
Matrix-free products: `Jv` = one JVP (forward-mode) through the model w.r.t. the block; `Jᵀu` = one VJP;
`Gv = Jᵀ(Jv)`.
- **Sketch** (randomized Nyström, one power iteration): Ω ∈ R^{d×ℓ} Gaussian (seeded), ℓ = r + 8;
  `Q = orth(G Ω)`; `Y = G Q`; shifted Nyström `Ĝ = Y (QᵀY)⁺ Yᵀ` truncated to rank r ⇒ `Ĝ_r = Û Ûᵀ`, `Û ∈ R^{d×r}`.
  Ranks r ∈ {8, 16, 32} (primary 32). Cost: 2ℓ G-products = 2ℓ (JVP+VJP) passes over the calibration set; memory d·ℓ.
- **Tail** (un-sketched part): Hutchinson `t̂r(G)` with 16 Rademacher probes (16 JVPs);
  `β = max(0, t̂r(G) − tr(Ĝ_r)) / tr(H_loc)`, `H_loc = I_{d_out} ⊗ (XXᵀ/N + damp·I)` (GPTQ input Hessian, damp = 1% of
  mean diagonal). Model of G used by the solver: `M = Ĝ_r + β H_loc`, quadratic `Q(δ) = ||Ûᵀδ||² + β δᵀH_locδ`.
- **Curvature constant** `L̂`: base points = W⁰ plus P−1 points at radius ρ·U(0,1) in random directions; at each, S
  start directions (normalised RTN-W3 residual, RTN-W2 residual, Gaussians); I iterations of the higher-order power
  step `u ← normalise(∇_u ||D²Phi[u,u]||²)` with `D²Phi[u,u]` = JVP-of-JVP; `L̂ = 1.5 · max` over everything.
  Synthetic: P=8, S=6, I=15. LLM (B2): P=4, S=2, I=5 (cost-capped; coverage measured).
- **Trust radius** ρ = 2.5·||δ_RTN-W3||_F (covers W2 RTN residuals ≈ 2.33× in expectation).
- **Grid / bytes.** Asymmetric uniform min–max grid, per row (synthetic) or per group of 128 inputs (LLM),
  scale + zero stored fp16. All arms share the identical grid ⇒ identical physical bytes
  (`b·d + 32·n_groups` bits); only integer codes differ. Byte report emitted per run.
- **Candidate solver (FQGQ).** init = GPTQ codes (H_loc, natural column order, no act-order). Objective = certificate
  `B(δ) = sqrt(Q(δ)) + (L̂/2)||δ||_F²` subject to `||δ||_F ≤ ρ` and legal codes. Search = **column-parallel greedy
  coordinate descent**: for each column j (passes = 4), every row proposes its best ±1 code move; proposals are sorted
  by individual gain and accepted jointly; if the joint objective does not decrease, keep the best half and retry
  (≤ 6 halvings). Incremental state: `Ûᵀδ` (O(r) per move) and `H_loc δ` row products. Identical algorithm on CPU toy
  and GPU (vectorised over rows).
- **Controls (same grid, same init, same search budget unless stated):** RTN; GPTQ (no search); GPTQ+CD on H_loc only
  (solver-capacity control); **Kron-G+CD** (YAQA-style metric: synthetic = nearest Kronecker product of exact G by
  power iteration; LLM = `H_O ⊗ H_I`, H_O from Fisher-sampled output-gradient outer products, H_I = XXᵀ/N);
  diagonal-G (separable ⇒ identical to RTN on a fixed grid; reported as such); AWQ (LLM only; reimplementation, scale
  search where foldable + clip search, i.e. its own grid, same format/bytes). QuIP#/AQLM: not compatible with the
  scalar W3 g128 format; listed as "not run" until a matched-byte official run is possible (Wave 3+).
- **Ablations (reported, not gated):** exact-G (no sketch), no-curvature (L̂ = 0, no ρ), ranks 8/16, Euclidean (= RTN).
- **GPTQ validation.** Our GPTQ is a reimplementation (labelled). Unit tests: (i) equality with Babai nearest-plane on
  the GPTQ lattice (reverse order, no clipping) per GPTQ–Babai; (ii) before Wave 2, equality of codes with the official
  IST-DASLab `gptq.py` `fasterquant` (blocksize 128, no act-order) on a random layer — required because the CDQ GPTQ
  reimplementation produced an anomalous PPL 376 (HANDOFF_STATUS §8.3).
- **Complexity.** Sketch: 2(r+8)+16 JVP/VJP passes; L̂: P·S·I second-order passes; solver: O(passes·d·(r+d_in)).
