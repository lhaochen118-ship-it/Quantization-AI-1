# FQGQ (Branch B) — Preregistration

threshold_version: **fqgq-prereg-v1** — frozen 2026-12-13 BEFORE any B1-01 data run. SHA-256 of this file is recorded
in every job manifest. No threshold, arm, regime, seed list or estimator setting may change after data are seen; a
changed hypothesis needs owner approval, a new candidate id, a new PREREG version and fresh seeds/data.
Candidate id: `fqgq-v1-cd-r32` (SPEC fqgq-spec-v1 §4). Plan source: V0.4 PDF §4 + job matrix + test cases B-T01..B-T16.

## B-G0 (B0-01) — prior art
PASS iff the audit verdict is GO or NARROWED-GO with an explicit remaining gap and exclusion list; NO-GO ⇒ stop B.
Gate nodes are additionally marked NEEDS_REVIEW for the coordinator.

## B-G1 (B0-02) — specification
PASS iff: SPEC defines Phi, J, G, R_x (with `R_xᵀR_x = F_x` unit-tested), quotient seminorm, the local bound with
explicit assumptions A1/A2 and trust region, estimator/sketch/solver contract and complexity; the bound is verified
numerically on a linear and a quadratic map (unit tests); no global certificate is claimed.

## B1-01 — CPU synthetic geometry falsification (gate B-G2)
### Synthetic family
Block W ∈ R^{8×16} (d=128), readout C ∈ R^{8×8} (k=8 classes, logit scale 2), N_cal = 32, N_ho = 32 held-out inputs
from the same distribution. z(x;W) = C σ(Wx). Nonlinearities: `lin` (σ=id, κ=0); `quad` σ(h)=h+(κ/2)h²;
`tanh` σ(h)=tanh(κh)/κ; `softmax` σ(h)=(m/κ)·softmax(κh); κ ∈ {0.3, 1, 3}. ⇒ 10 nonlinearity settings.
Inputs: x = U_x diag(s) g, g~N(0,I), power-law spectrum s_i = i^{-1/2}, rank r_x. Readout C = A Bᵀ of rank r_c.
Nullspace regimes: `none` (r_x=16, r_c=8), `in` (r_x=4, r_c=8), `out` (r_x=16, r_c=2), `both` (r_x=8, r_c=4).
40 cells (10 nonlinearity × 4 regimes) × seeds 0..19 (20 seeds). F at W⁰ on each input set.
Grid: W3 primary (W2 diagnostic), per-row asymmetric min–max, fp16 scale+zero ⇒ 3·128+8·32 = 640 bits for every arm.
Trust radius ρ = 2.5·||δ_RTN3||_F.

### Perturbation population per (cell, seed)  (B-T09/B-T10)
RTN3, RTN2; stochastic rounding W3 ×8 and W2 ×8; GPTQ3, GPTQ2; random legal ±1 code moves from RTN3 on 10% of
coordinates ×8; aligned δ = ||δ_RTN3||·s·(cosθ u_S + sinθ u_N), u_S random unit vector in the top-8 eigenspace of the
exact calibration G, u_N random unit vector in the span of the bottom 50% eigenvectors, θ ∈ {0, π/16, …, π/2} (9),
s ∈ {0.5, 1, 2, 4} (36). 64 perturbations. "In-TR" = ||δ||_F ≤ ρ; others are out-of-TR diagnostics.

### Metrics
- predicted (candidate, primary): `D̂ = δᵀĜ₃₂δ` (Nyström sketch on calibration inputs, SPEC §4);
  diagnostics: r=8,16, exact G, Kron-G, diag-G, Euclidean ||δ||², GPTQ proxy δᵀH_locδ.
- actual: `D = ||Phi_ho(W⁰+δ) − Phi_ho(W⁰)||²` on **held-out** inputs (R frozen at W⁰ on held-out inputs).
- certificate (calibration inputs): `B = ||J_cal δ|| + (L̂/2)||δ||²` with exact JVP and L̂ per SPEC §4 (P=8,S=6,I=15,
  safety 1.5); covered iff `||Phi_cal(W⁰+δ) − Phi_cal(W⁰)|| ≤ B·(1+1e-9)`.
- cell validity ratio `κ_cell` = median over seeds of `(L̂/2)ρ² / median_{in-TR δ}||J_cal δ||`.

### B-G2 criteria (all required)
- **G2a prediction**: Spearman(D̂, D) over in-TR perturbations, averaged over the 20 seeds, ≥ **0.80** in **every**
  cell with κ_cell ≤ 0.5 ("certificate-local cells"). Cells with κ_cell > 0.5 are reported and must be flagged by the
  certificate (abstain). Vacuity guard: ≥ 50% of the 36 nonlinear cells must be certificate-local, else G2a FAIL.
- **G2b coverage**: certificate coverage over in-TR perturbations pooled over seeds ≥ **0.95** in **every** one of the
  40 cells.
- **G2c discrete wins** (B-T12): arms RTN, GPTQ, GPTQ+CD(H_loc), Kron-G+CD, diag-G(=RTN) vs candidate FQGQ-r32, all at
  W3 on the same grid. Win regimes predeclared: `out` and `both` × {lin, quad κ.3, quad κ1, tanh κ.3, tanh κ1,
  softmax κ.3, softmax κ1} = 14 cells. Per cell: paired relative reduction of held-out actual distortion D vs the
  strongest control (lowest mean D in that cell) over 20 seeds; one-sided 95% paired bootstrap LCB (10,000 resamples of
  seeds, seed 12345). PASS iff point gain > 0 in all 14 cells AND LCB > 0 in ≥ 80% (≥ 12/14) AND mean gain over the
  14 cells ≥ 5%.
- **Validity (else INVALID, not PASS)**: unit tests pass; B-T11 basis-invariance relative residual of exact-G quotient
  norm ≤ 1e-8 for cond(A) ≤ 1e3 (float64) and perturbation-ranking Kendall τ = 1; identical bytes across arms.
- Reported, not gated: exhaustive integer oracle (B-T12) on tiny blocks (2×4, W2, k=4, N=16; regimes none/out;
  lin and tanh κ1; 20 seeds) — optimality gap of each arm; out-of-TR coverage; held-out transfer coverage; sketch
  ranks; no-curvature / exact-G ablations; W2 discrete results; null-direction leakage in `lin` cells.
Kill (plan): geometry fails to predict actual finite-perturbation distortion (G2a), bound not conservative (G2b), or
geometry does not win where it should (G2c) ⇒ B-G2 FAIL ⇒ Branch B stops before GPU.

## B2-01 — Qwen2.5-0.5B single-block micro-pilot (gate B-G3) — prepared, launch only after B-G2 PASS
Model `Qwen/Qwen2.5-0.5B` (offline asset qtri-asset-qwen-small), bf16 weights, fp32 for sketch/solver math.
Blocks: layers.{2,21}.{self_attn.o_proj, mlp.down_proj}; one block quantized at a time. Seed 17.
Data (qtri-asset-data): calibration = 16 C4-train-00000 docs ranked by SHA-256("fqgq-b2-01-calib"+text), first 512
tokens (docs ≥ 512 tokens only); calibration subset 8 = first 8 of them. Held-out = 32 C4-validation-00000 docs ranked
by SHA-256("fqgq-b2-01-heldout"+text), 512 tokens. PPL = WikiText-2 validation, 32 windows of 512 tokens (contiguous).
Format W3A16, asymmetric, group 128, fp16 scale+zero, identical byte report for all arms.
Arms: RTN, GPTQ (reimpl., validated vs official gptq.py), AWQ (reimpl.), GPTQ+CD(H_loc), Kron-G+CD (YAQA-style,
reimpl.), FQGQ r ∈ {8,16,32} × calib {8,16} (primary r=32, calib 16), FQGQ-noCurv (r=32, calib 16).
Held-out distortion = mean per-token KL(p_FP || p_q) on held-out tokens (top-256+tail support, chunked logits).
All batched GPU passes go through `fqgq/bs_fallback.py` (byte-identical copy of ops/shared/bs_fallback.py, sha256
24a3b69d…ea71f); per-item reductions only, so results do not depend on batch size.
**B-G3 PASS iff** (i) FQGQ primary has ≥ 5% lower held-out KL than the strongest same-byte arm among {RTN, GPTQ, AWQ,
GPTQ+CD, Kron-G+CD} on ≥ 3/4 blocks; (ii) its WikiText-2 PPL ≤ 1.01 × that strongest arm's PPL on every block;
(iii) offline-time ratio (FQGQ sketch + L̂ + solve, excluding the shared GPTQ init) / (GPTQ time incl. its calibration
forward) ≤ 1.5 per block, median over blocks. Reported: actual-vs-predicted scatter, certificate coverage on
perturbations, sketch error vs rank, rank stability. W2A16 diagnostic only after W3 passes.
