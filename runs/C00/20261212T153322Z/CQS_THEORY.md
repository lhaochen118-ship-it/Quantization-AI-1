# CQS_THEORY — an input-local, compositional output-error certificate for quantized pre-norm transformers

Job W0-05 / C00 (gate C-G0). Proofs: `proof_notes.md` (lemma IDs in brackets). Implementation: `cqs_cert.py`.
Tests: `toy_certificate_tests.py`. Results and decision: `C00_GATE.md`, `results.json`.

## 1. What is certified

**Inputs.** The certificate takes:
* a clean model `F_θ`, a perturbed ("quantized") model `F_θ~` with **arbitrary** `θ~`;
* a clean token sequence `X`;
* per-token input radii `ρ_t`.

**Output.** It returns either `NOT_CERTIFIED`, or a vector `B` such that

> for every `X~` with `||X~_t − X_t|| ≤ ρ_t` (all `t`):  `||F_θ~(X~)_t − F_θ(X)_t|| ≤ B_t` (all `t`)   **[T1]**

`F` is a Llama/Qwen-style pre-norm decoder stack:
* `x → x + Attn(RMSNorm(x)) → · + SwiGLU(RMSNorm(·))`;
* RoPE on q/k, causal softmax attention, MHA/GQA/MQA, optional q/k/v biases;
* a final RMSNorm.

`ρ = 0` gives the pure weight-quantization error at `X`. `ρ > 0` adds robustness over an input neighbourhood, which
is where a certificate says more than a measurement.

**Input-local.** Every constant is computed from the clean activations of `F_θ` at `X`, plus, for the local split,
from the quantized sub-layers evaluated at those same clean activations. The certificate makes no claim about any
other input. There is no global Lipschitz or global error guarantee anywhere.

## 2. Explicit domain and assumptions

| item | statement |
|---|---|
| A1 | exact real arithmetic; implementation float64; tolerance rel 1e-9, abs 1e-12 ([L12]). fp16/bf16 kernel rounding NOT covered |
| A2 | architecture exactly as in §1 (rotate-half RoPE with absolute positions, causal, no sliding window/ALiBi/soft-cap, SiLU-GLU) |
| A3 | RMSNorm `ε ≥ 0` handled exactly; if `ε = 0` the error ball must not contain 0 |
| A4 | **domain**: at every RMSNorm site the propagated bound satisfies `e_t ≤ (1−κ)||x_t||`, `κ = 1/2`, `s_min > 0`, all finite. Checked at run time; otherwise `NOT_CERTIFIED` ([L3]) |
| — | no assumption on `θ~` (no RTN model, no randomness, no independence, no small-perturbation assumption) |
| — | no independence between tokens/layers/errors; only triangle inequalities and operator norms are used ([L2]) |

## 3. Certificate algorithm (per sequence)

```
e ← ρ                                                      # per-token bound on residual-stream error
for each block l (clean activations a_l of F_θ at X):
    cand1 ← SUBLAYER_CHAIN(θ_l, θ~_l, a_l, e)              # joint chain, see below
    cand2 ← ||B~_l(x_l) − B_l(x_l)||  (exact, clean input)  # [L2c] block split
            + SUBLAYER_CHAIN(θ~_l, θ~_l, a~_l, e)          #   modulus of the quantized block at x_l
    e ← min(valid candidates)  (token-wise)                # [R0]; NOT_CERTIFIED if none is in-domain
B ← [L3](final RMSNorm with gain, e)                        # NOT_CERTIFIED if out of domain

SUBLAYER_CHAIN(θ, θ~, a, e):
    eu  ← e / s_min(x)            (domain check)            # [L3] on u(x) = x/s(x); gain folded into next linear [L3c]
    ea  ← min( ATTN(θ, θ~, eu), ||Attn~(n)−Attn(n)|| + ATTN(θ~, θ~, eu) )   # [L2b]
    em_in ← e + ea                                          # [L2]
    eu2 ← em_in / s_min(x_mid)    (domain check)            # [L3]
    em  ← min( MLP(θ, θ~, eu2), ||MLP~(n2)−MLP(n2)|| + MLP(θ~, θ~, eu2) )  # [L2b]
    return em_in + em                                       # [L2]
```

`ATTN(·)` ([L4]–[L8b]) is, per token `t`, the minimum of three valid bounds.

**Logit bounds [L5].** `|dz_ts| ≤ β_ts` is the minimum of two forms:
* the Cauchy–Schwarz form (the brief's candidate);
* a structured form. It uses the exact RoPE-rotated constants `q_t·R_s qk_s` and `(R_t qq_t)·k_s`, the exact vectors
  `a_ts = W~_kᵀR_sᵀq_t` and `b_ts = W~_qᵀR_tᵀk_s`, and a second-order term `ε_q ε_k`.

**The three attention bounds.**
1. **Box/TV form.** Softmax change from the oscillation lemma, `||p~−p||_1 ≤ 2 tanh(R/4)` with `R ≤ β_(1)+β_(2)`
   ([L6]; tight, attained). Combined with the p-weighted box bounds `|p~_s−p_s| ≤ p_s ρ_s` ([L6b]). The output
   change is `≤ TV·diam{v_s}` or `≤ min_c Σ p_s ρ_s||v_s−c||` (with `Σ(p~−p)=0`), plus value-error terms ([L7]).
2. **First-order + remainder form [L7c, L7d].** Because `Σ p_s(v_s−o)=0`, the log-partition shift cancels exactly.
   * The softmax term equals `Σ p_s dz_s (v_s−o)`, plus a remainder bounded by `φ(ξ)=e^ξ−1−ξ`.
   * The query side contributes `||Σ_s p_s(v_s−o)b_tsᵀ||·e_t`, a matrix norm that captures cancellation.
3. **Jacobian form [L8b].** The first-order part of the whole sub-layer (all heads, value path, key path, query path,
   `W_o`) is the exact Jacobian `J_ts` at the clean point.
   * Its contribution is bounded by `min(Σ_s||J_ts||e_s, ||[J_t·]||·||e||, ||[J_ts e_s]_s||·sqrt(t+1))`.
   * The exact constant vector `K_t` is computed, and the second-order remainder is bounded rigorously.

**Heads and output projection [L8].**
* MHA/GQA: the `k`/`v` of the group of each query head. Per-head operator norms.
* Concatenation: `sqrt(Σ_h D_h²)`. Output projection: `min(||W~_o||·sqrt(Σ D_h²), Σ_h||W~_o^{(h)}||D_h) + ||dW_o ocat + db_o||`.

`MLP(·)` ([L9]–[L10]) is the minimum of five valid SwiGLU bounds (A–E). The tightest in practice is (E): the
mean-value theorem with interval slopes.
* `silu'(ξ_i) ∈ [m_i, M_i]`, the exact range of `silu'` on `[a_i−α_i, a_i+α_i]`.
* `α_i` is the row-wise ℓ2→ℓ∞ bound on `|da_i|` [L1r].
* The first-order part is the norm of `W~_d[diag(silu a)W~_u + diag(k0⊙b)W~_g]`, i.e. the Jacobian at midpoint
  slopes.
* The rest is a slope-spread term `||W~_d diag(b⊙ω)||·||da||` and a second-order term `≤ ||W~_d||·||cm⊙α⊙β||`.
* `c = sup|silu'| = 1.0998393…` is proven exactly ([L9]: the critical points solve `x tanh(x/2) = 2`).

## 4. Answers to the brief's suggested inequalities (verified or fixed)

| brief | status |
|---|---|
| TC-C00-01 `‖W~x~−Wx‖ ≤ ‖W~‖‖d‖ + ‖dW x‖`, with bias | correct; proven with bias [L1]; tight (adversarial err/bound → 1). Row-wise version added [L1r] |
| TC-C00-02 `‖h~(x~)−h(x)‖ ≤ ‖d‖ + L_{g~}‖d‖ + ‖g~(x)−g(x)‖`; no independence | correct [L2, L2b]. Used at sub-layer and block granularity [L2c]. The modulus is not linear in `e` (second-order terms), so the recursion is `e_{l+1} ≤ e_l + ε_l + Λ_l(e_l)` |
| TC-C00-03 `‖N(x)−N(x')‖ ≤ 2‖γ‖∞‖x−x'‖/s_min` | valid but **loose by 2**. The Jacobian norm of `x/s(x)` is exactly `1/s(x)`, so the constant is 1 [L3] (asymptotically tight). The gain is folded into the next linear [L3c]. `min(s(x),s(x'))` is not usable because `x'` is unknown; the mean-value sup over the ball gives `s_min` |
| TC-C00-04 `p~/p ∈ [e^{−R},e^{R}]`, `‖p~−p‖_1 ≤ min(2, e^R−1)` | valid but loose. Replaced by the tight `2 tanh(R/4)` [L6] (equality attained), plus p-weighted bounds [L6b] |
| TC-C00-04 `‖V~ᵀp~−Vᵀp‖ ≤ max‖dv‖ + max‖v−c‖‖p~−p‖_1` | valid; improved to `TV·diam`, p-weighted centres, and the first-order form with exact log-partition cancellation [L7, L7c, L8b] |
| RoPE: norms preserved | correct [L4]. Enters after the q/k projection and before the dot product. The exact inner products use explicit `R_s, R_t` |
| SwiGLU `|silu(a~)b~ − silu(a)b| ≤ |a~||db| + c|b||da|`, `c ≈ 1.0998` | correct (uses `|silu(y)| ≤ |y|`) [L10 A]. `c = 1.0998393…` proven [L9]. Interval-slope and path-norm forms are much tighter [L10 D, E] |

## 5. What the tests measure (TC-C00-05)

**Random cases** (>= 2000 per item; all float64):
* Isolated components: linear, RMSNorm, softmax lemma (box form), attention sub-layer, SwiGLU sub-layer.
* Single block.
* Composed 2-block model with final norm. Configuration: d=64, T=16, SwiGLU hidden 128, MHA (2×32), MQA (2 heads,
  1 kv) and GQA (4×16, 2 kv), RoPE, ε ∈ {1e-6, 1e-5}, Gaussian or t₃ weights, q/k temperature {1, 2.5}, optional
  biases, optional outlier channels/tokens, RTN asymmetric int3/int4/int8 with group 32/64, optional 8-bit gains,
  bias noise, and `ρ/||x|| ∈ {0, 1e-3, 1e-2}`.

**Adversarial counterexample search.** Projected Adam ascent on error/bound:
* over the input ball (fixed bound);
* jointly over the input and the quantized weights themselves, with the bound recomputed differentiably. The theorem
  must hold for every `θ~`.

**Out-of-domain probes.** Tiny-norm tokens, balls reaching the origin, and non-finite inputs. All must be
`NOT_CERTIFIED`.

**Intent-to-treat accounting.** A `NOT_CERTIFIED` case inside the stated input domain counts as ratio `+∞`. This was
fixed in the pre-registration addendum before the final run, so a certificate that shrinks its own domain cannot
hide vacuity.

**Oracle coverage ceiling.** The fraction of cases whose *realised* errors already satisfy A4 at every RMSNorm site.
No sound certificate under A4 can exceed it.

## 6. Status and limits (see C00_GATE.md for the numbers)

**Soundness.** Expected to hold, and checked: zero violations is a gate criterion.

**Single-step tightness.** Each lemma is attained or nearly attained by the adversarial search: linear, attention,
SwiGLU and the softmax lemma reach err/bound ≈ 1. So the individual inequalities are not loose in the worst case.

**Where vacuity comes from.** The interface between sub-layers and blocks is a per-token **norm**. Through attention,
a norm ball of input error allows worst-case directions. These directions:
* align with `W~_kᵀR_sᵀq_t` for every key separately;
* move softmax mass between near-tied keys;
* through SwiGLU, add second-order terms that grow with the ball radius.

On realised (non-adversarial) error vectors, the propagated radius overestimates the true error by large factors.
At depth 2 this pushes the propagated bound past the RMSNorm domain (A4) for most toy cases. This is a property of
norm-interface composition, not a proof error.

**What would fix it (for C01/C02, if pursued).**
* Direction-aware interfaces: affine/zonotope error forms that carry first-order maps between blocks, or the
  per-block Jacobian chain [L8b]/[L10 E] composed as matrices rather than norms.
* Narrower declared domains.
* Bounds that use statistics of the input distribution, which would make the certificate a statistical rather than a
  worst-case statement.
* Deployment rounding must be added ([L12]).

## 7. Measured outcome (run `runs/C00/20261212T153322Z`, seed 20261212)

**Soundness.** 0 violations across all random tests and all adversarial searches, including the supplementary
backtracking search over weights. All 600 out-of-domain cases were rejected (`NOT_CERTIFIED`).

**Per-component ratio bound/err.**

| component | median | p90 |
|---|---|---|
| linear | 1.12 | 2.34 |
| rmsnorm | 2.12 | 3.89 |
| softmax box | 2.05 | 6.58 |
| attention | 2.59 | 39.2 |
| SwiGLU | 1.23 | 10.6 |

**Composed (L=2, pre-registered distribution).**
* Certified in only 3.75% of cases, against an oracle A4 ceiling of 78%.
* The ITT median is therefore `inf`.
* On the cases it does certify: median 31.1, p90 81.8.

**Outcome.** The certificate is sound but vacuous for the composed model at the pre-registered criterion, so
C-G0 is **FAIL**. See `C00_GATE.md`.
