# C00 proof notes — CQS input-local output-error certificate

Every inequality used by `cqs_cert.py` is stated and proved here. Lemma IDs in square brackets are the IDs quoted in
code comments (checked mechanically by `run.py`, criterion C-G0-6).

## 0. Notation, setting, assumptions

* `||v||` is the Euclidean norm of a vector. `||A||` is the spectral norm (largest singular value) of a matrix.
  `||v||_inf = max_i |v_i|`. `diag(v)` is the diagonal matrix with diagonal `v`. `⊙` is the elementwise product.
* Model (one sequence of `T` tokens, width `d`, `L` blocks), with clean parameters `θ` and **arbitrary** perturbed
  ("quantized") parameters `θ~`. Nothing is assumed about how `θ~` was produced: no RTN model, no randomness, no
  independence, no bound on `θ~ − θ`. Any parameter may be perturbed: projections, biases and RMSNorm gains.

  ```
  x_{l+1/2} = x_l + Attn_l(N1_l(x_l)),   x_{l+1} = x_{l+1/2} + MLP_l(N2_l(x_{l+1/2})),   y = Nf(x_L)
  N(x) = γ ⊙ u(x),  u(x) = x / s(x),  s(x) = sqrt(||x||²/d + ε),  ε ≥ 0
  Attn: q_t = R_t(W_q n_t + b_q), k_s = R_s(W_k n_s + b_k), v_s = W_v n_s + b_v   (per head; GQA: query head h
        uses kv group g(h)),  z_ts = q_t·k_s/sqrt(d_h) for s ≤ t (causal),  p_t = softmax(z_t·),
        o_t = Σ_{s≤t} p_ts v_s,  out_t = W_o [o_t^1;…;o_t^H] + b_o
  MLP:  a = W_g n + b_g,  b = W_u n + b_u,  h = silu(a) ⊙ b,  m = W_d h + b_d
  ```
* Clean input `X` (T×d). Perturbed input `X~` with `||X~_t − X_t|| ≤ ρ_t` for every token. The quantity we bound is
  `||F_θ~(X~)_t − F_θ(X)_t||` for every token `t`: weight perturbation and input perturbation together.
* "Clean activations" are the activations of the clean model at `X`; they are known (computed) and are the only
  data-dependent inputs of the certificate. The certificate is therefore **input-local**: it says nothing about
  any other input, and there is no global guarantee.

Assumptions:
* **A1** exact real arithmetic for the model and the certificate (float64 rounding is treated in [L12]).
* **A2** architecture exactly as above: pre-norm, RMSNorm, rotate-half RoPE with absolute positions 0..T−1, causal
  softmax attention (no sliding window, no ALiBi, no soft-capping), GQA with H divisible by H_kv, SwiGLU with SiLU,
  residual adds, no dropout.
* **A3** `ε ≥ 0`; if `ε = 0`, the domain of [L3] must exclude the origin.
* **A4** the declared domain of [T1] (RMSNorm denominators) holds; it is checked at run time, and out-of-domain
  inputs are rejected (`NOT_CERTIFIED`).

## [R0] Remark: minimum of valid bounds

If `a ≤ b_1` and `a ≤ b_2`, then `a ≤ min(b_1, b_2)`. The code often evaluates several valid bounds for the same
quantity and keeps the smallest. This is sound when each bound is valid by its own lemma. No bound is chosen by
looking at the true error.

## [L1] Linear map with weight, bias and input perturbation (TC-C00-01)

**Statement.** Let `y = Wx + b` and `y~ = W~x~ + b~`, with `x~ = x + δ` and `||δ|| ≤ e`. Then
`||y~ − y|| ≤ ||W~|| e + ||(W~ − W)x + (b~ − b)||`.
The second term is computed exactly at the known clean `x`. If `x` is unknown, it can be relaxed to
`||W~ − W|| ||x|| + ||b~ − b||`.

**Proof.** `y~ − y = W~(x + δ) + b~ − Wx − b = W~δ + (W~ − W)x + (b~ − b)`. Apply the triangle inequality and
`||W~δ|| ≤ ||W~|| ||δ||`. ∎

**Tightness.** Equality holds when `δ` is a top right singular vector of `W~` scaled to `e`, and `W~δ` is parallel to
`(W~ − W)x + Δb`. The adversarial search reaches err/bound ≈ 0.999.
**Head blocks.** Apply the lemma to each row block (one attention head) using that block's own spectral norm.

## [L1r] Row-wise (ℓ2→ℓ∞) version

**Statement.** Under the setting of [L1],
`|(y~ − y)_i| ≤ ||W~_{i,:}|| e + |((W~ − W)x + b~ − b)_i|` for every row `i`.

**Proof.** Take component `i` of the identity in [L1]. Then use Cauchy–Schwarz:
`|W~_{i,:}δ| ≤ ||W~_{i,:}|| ||δ||`. ∎

## [L2] Residual composition (TC-C00-02)

**Statement.** Let `h(x) = x + g(x)` and `h~(x) = x + g~(x)`. If `||x~ − x|| ≤ e` and `G` is any valid bound on
`||g~(x~) − g(x)||`, then `||h~(x~) − h(x)|| ≤ e + G`.

**Proof.** `h~(x~) − h(x) = (x~ − x) + (g~(x~) − g(x))`. Apply the triangle inequality. ∎

**No omitted correlated terms.** The triangle inequality holds for arbitrary, fully correlated error vectors. No
squared-norm expansion is used, so no cross term `2⟨x~ − x, g~(x~) − g(x)⟩` is dropped. No independence between
layers, tokens or quantization errors is assumed anywhere.

**Per-token vectors.** Attention mixes tokens. The bound for the residual stream is therefore a vector
`e = (e_1..e_T)`, and each sub-layer bound for token `t` may use `e_s` for all `s ≤ t`.

## [L2b] Local split at the clean point

**Statement.** For any maps `g` and `g~` and any points `x`, `x~`:
`||g~(x~) − g(x)|| ≤ ||g~(x) − g(x)|| + ||g~(x~) − g~(x)||`.

**Proof.** Use the triangle inequality after adding and subtracting `g~(x)`. ∎

**Use.**
* The first term is the exact local quantization error of the sub-layer at its known clean input. It is the
  non-linear analogue of the exact term `||(W~−W)x||` in [L1], and is computed by one forward pass of the quantized
  sub-layer on the clean activation.
* The second term is the local perturbation modulus of the quantized map. It is bounded by the same lemmas with
  `θ = θ~`, i.e. zero weight error.
* Composing over blocks gives the brief's recursion `e_{l+1} ≤ e_l + ε_l + Λ_l(e_l)`. Here `ε_l` is exact and
  `Λ_l(·)` is the certified modulus (non-linear in `e`: it contains second-order terms). When `Λ_l(e) ≤ L_l e`, this
  reduces to `e_{l+1} ≤ (1 + L_l) e_l + ε_l`.
* With zero input error, the split makes the first sub-layer bound exact. This happens by construction, and the
  report states it (component ratios are given separately for zero and non-zero input error).

## [L2c] Block-level split

**Statement.** [L2b] applied with `g = B_l` (the whole block):
`||B~_l(x~) − B_l(x)|| ≤ ||B~_l(x) − B_l(x)|| + ||B~_l(x~) − B~_l(x)||`.

**Notes.**
* The first term is the exact block-local quantization error at the clean block input.
* The second term is bounded by running the sub-layer chain ([L2]–[L10]) of the quantized block at `x` with zero
  weight error.
* The code keeps the minimum of this candidate and the plain sub-layer chain ([R0]), token by token. Each candidate
  is used only if its own RMSNorm domain checks pass.

## [L3] RMSNorm local bound (TC-C00-03)

**Statement.** Let `u(x) = x/s(x)` with `s(x) = sqrt(||x||²/d + ε)`. Suppose `||x~ − x|| ≤ e` and
`s_min := sqrt(max(||x|| − e, 0)²/d + ε) > 0`. Then:
1. `||u(x~) − u(x)|| ≤ e / s_min`.
2. With gains, `||γ~ ⊙ u(x~) − γ ⊙ u(x)|| ≤ ||γ~||_inf e / s_min + ||(γ~ − γ) ⊙ u(x)||`.

**Proof.**
1. `u` is smooth wherever `s > 0`, with Jacobian `Du(z) = (1/s)(I − z zᵀ/(d s²))`, `s = s(z)`. The symmetric matrix
   `I − z zᵀ/(d s²)` has eigenvalue `1` on `z^⊥` (multiplicity d−1). Along `z` its eigenvalue is
   `1 − ||z||²/(d s²) = ε/s² ∈ [0, 1]`. Hence `||Du(z)|| = 1/s(z)`. This also holds at `z = 0` when `ε > 0`.
2. The segment `[x, x~]` lies in the ball `B(x, e)`, which is convex. Every `z` in the ball has
   `||z|| ≥ max(||x|| − e, 0)`, so `s(z) ≥ s_min > 0`.
3. By the mean-value inequality,
   `||u(x~) − u(x)|| ≤ sup_{z∈[x,x~]} ||Du(z)|| ||x~ − x|| ≤ e/s_min`. This proves part 1.
4. For part 2, write `γ~ ⊙ u(x~) − γ ⊙ u(x) = γ~ ⊙ (u(x~) − u(x)) + (γ~ − γ) ⊙ u(x)`, and use
   `||γ~ ⊙ v|| ≤ ||γ~||_inf ||v||`. ∎

**Constant.** The brief's candidate constant 2, `2||γ||_inf e/s_min`, is valid but loose by a factor 2. It comes from
the cruder split `x~/s~ − x/s = (x~ − x)/s~ + x(1/s~ − 1/s)`. The mean-value argument gives constant 1. This constant
is asymptotically tight: for `e → 0` and `δ ⊥ x`, the ratio bound/error → `s(x)/s_min → 1` (adversarial search
reaches ≈ 0.7 at finite `e`).
**ε handling.**
* `ε` enters `s_min` exactly.
* If `ε > 0`, the bound is finite for every `e`, but beyond the domain it degrades to `≈ e/sqrt(ε)` and is
  uninformative.
* If `ε = 0` and the ball contains the origin, `u` is discontinuous and no bound exists.

**Declared domain (TC-C00-03).** The certificate requires `e ≤ (1 − κ)||x||` with `κ = 1/2`, plus `s_min > 0` and
finiteness. Under this domain, `s_min² ≥ κ²||x||²/d + ε ≥ κ² s(x)²`. So the bound is at most `2/s(x)` times `e`,
i.e. at most twice the clean Jacobian norm. Out-of-domain inputs return NOT_CERTIFIED: tiny-norm tokens, balls
reaching the origin, and non-finite values. The probes in `raw_out_of_domain.csv` check this.

## [L3c] Gain folding

**Statement.** For any linear map, `W(γ ⊙ u) = (W diag(γ)) u`. Hence a linear layer after RMSNorm can be treated by
[L1] with `W' = W diag(γ)`, `W~' = W~ diag(γ~)`, input `u` and input error `e/s_min` from [L3] part 1.

**Proof.** The identity is exact. [L1] then applies verbatim, and the gain perturbation is included exactly in
`(W~' − W')u`. ∎

**Benefit.** This avoids the factor `||γ||_inf`, which is large for outlier gains. The gains stay unquantized and
unfused in the model. Folding is used only inside the bound.

## [L4] RoPE (where it enters, and why norms are preserved)

**Statement.** `R_t` acts on each pair `(i, i + d_h/2)` as a planar rotation by angle `t·θ_i`. It is orthogonal:
`R_tᵀ R_t = I`. Hence `||R_t a|| = ||a||` and `(R_t a)·b = a·(R_tᵀ b)`.

**Where RoPE enters.**
* It is applied to `q` and `k` after the projection and bias, and before the dot product. Values are not rotated.
* Therefore `dq_t = R_t(W~_q dn_t + (W~_q − W_q)n_t + Δb_q)` and `||dq_t||` obeys [L1] unchanged. The same holds for
  `k`.
* Every inner product between rotated vectors is formed exactly with the explicit rotations: the constants `c_ts`
  and the vectors `a_ts`, `b_ts` in [L5]. Positions are absolute indices of the given sequence.

**Proof.** A rotation matrix in each 2-D plane is orthogonal, and a block-diagonal matrix of orthogonal blocks is
orthogonal. ∎

## [L5] Logit perturbation (TC-C00-04)

**Statement.** Let `z_ts = q_t·k_s/sqrt(d_h)`, `dq = q~ − q`, `dk = k~ − k`, `||dq_t|| ≤ ε_q,t`,
`||dk_s|| ≤ ε_k,s`, and `||dn_s|| ≤ e_s`. Then `|dz_ts| ≤ β_ts`, where `β` is the minimum of:
* **(a)** `((||q_t|| + ε_q,t) ε_k,s + ε_q,t ||k_s||)/sqrt(d_h)`.
* **(b)** `(|q_t·R_s qk_s| + ||a_ts|| e_s + |(R_t qq_t)·k_s| + ||b_ts|| e_t + ε_q,t ε_k,s)/sqrt(d_h)`, where
  * `a_ts = W~_kᵀ R_sᵀ q_t` and `b_ts = W~_qᵀ R_tᵀ k_s`;
  * `qk_s = (W~_k − W_k)n_s + Δb_k` and `qq_t = (W~_q − W_q)n_t + Δb_q` (exact, pre-RoPE).

**Proof.** `q~·k~ − q·k = q·dk + dq·k + dq·dk`.
* (a): `q·dk + dq·dk = q~·dk`, so `|q~·dk| ≤ (||q|| + ε_q) ε_k` and `|dq·k| ≤ ε_q ||k||`.
* (b): By [L4], `q_t·dk_s = q_t·R_s(W~_k dn_s + qk_s) = a_ts·dn_s + q_t·R_s qk_s`, which gives
  `|a_ts·dn_s| ≤ ||a_ts|| e_s`. Symmetrically, `dq_t·k_s = b_ts·dn_t + (R_t qq_t)·k_s`. Finally,
  `|dq·dk| ≤ ε_q ε_k`. ∎

**GQA.** `k`, `W_k` and `qk` are those of the kv group `g(h)`.

## [L6] Softmax oscillation lemma (tight)

**Statement.** Let `p = softmax(z)`, `p~ = softmax(z + δ)` and `R = osc(δ) = max_s δ_s − min_s δ_s`. Then
`||p~ − p||_1 ≤ 2 tanh(R/4)`. The constant is attained.

**Proof.**
1. Let `r_s = p~_s/p_s = e^{δ_s − Λ}` with `Λ = log Σ_j p_j e^{δ_j}`. Since `Λ` is a p-average in log-sum-exp
   form, `Λ ∈ [min δ, max δ]`.
2. Write `α = Λ − min δ ∈ [0, R]`. Then `log r_s ∈ [−α, R − α]`.
3. Let `A = {s : r_s > 1}` and `m = p(A)`. Since `Σ_s p_s(r_s − 1) = 0`,
   `TV := ½||p~ − p||_1 = Σ_A p_s(r_s − 1) = Σ_{A^c} p_s(1 − r_s)`.
4. Hence `TV ≤ min(m U, (1 − m) W)` with `U = e^{R−α} − 1` and `W = 1 − e^{−α}`. Over `m`, this minimum is at most
   `UW/(U + W)`.
5. Write `v = e^{−α} ∈ [e^{−R}, 1]`. Then `UW/(U + W) = (e^R v − 1)(1 − v)/(v(e^R − 1))`, and the numerator over
   `v` is `e^R + 1 − e^R v − 1/v`. This is maximised at `v = e^{−R/2}`, with value `(e^{R/2} − 1)²`.
6. Therefore `TV ≤ (e^{R/2} − 1)²/(e^R − 1) = (e^{R/2} − 1)/(e^{R/2} + 1) = tanh(R/4)`.

**Attainment.** Take `z` constant and shift a set of p-mass `m = 1/(1 + e^{R/2})` by `R`. The run measures
err/bound = 1.000 up to discretisation (`softmax_extremal_attainment` in `results.json`). ∎

**Corollary (box).** If `|δ_s| ≤ β_s`, then `osc(δ) ≤ β_(1) + β_(2)` (sum of the two largest; 0 if there is only one
key). This holds because `max δ − min δ ≤ |δ_i| + |δ_j|` for some `i ≠ j`.

**Comparison.** The brief's `min(2, e^R − 1)` is valid, but it is about 2× looser for small `R` and much looser for
large `R`.

## [L6b] Box form with clean probabilities

**Statement.** Suppose `|δ_s| ≤ β_s`. Define:
* `Λ+ = log Σ p_s e^{β_s}` and `Λ− = −log Σ p_s e^{−β_s}`;
* `ρ_s = max(e^{β_s + Λ−} − 1, 1 − e^{−β_s − Λ+})` and `u_s = e^{β_s + Λ−}`.

Then:
1. `|p~_s − p_s| ≤ p_s ρ_s`.
2. `p~_s ≤ p_s u_s`.
3. `TV ≤ min(tanh(R/4), Σ_{s≠j} p_s ρ_s for every j, 1)`.

**Proof.**
1. `Λ(δ) = log Σ p_j e^{δ_j}` is increasing in each `δ_j`, so `Λ ∈ [−Λ−, Λ+]`.
2. Hence `log r_s = δ_s − Λ ∈ [−β_s − Λ+, β_s + Λ−]`, which gives parts 1 and 2.
3. Let `w = p~ − p`. Since `Σ w = 0`, we have `|w_j| ≤ Σ_{s≠j}|w_s|` for every `j`, so `||w||_1 ≤ 2Σ_{s≠j}|w_s|`. The
   tanh term is [L6] with its corollary. ∎

## [L7] Value aggregation (TC-C00-04)

**Setting.** For one head and one query `t`: `o = Σ p_s v_s`, `o~ = Σ p~_s v~_s`, `w = p~ − p` (with `Σ w = 0`),
`dv_s = v~_s − v_s`, `||dv_s|| ≤ ε_v,s = ||W~_v|| e_s + ||qv_s||` [L1].

**Identities.**
* (a) `o~ − o = Σ p~_s dv_s + Σ w_s v_s`.
* (b) `o~ − o = Σ p_s dv_s + Σ w_s v~_s`.

**Bounds.**
* `W1 := ||Σ p~_s dv_s|| ≤ min(max_{s≤t} ε_v,s, Σ p_s u_s ε_v,s)`. The first is a convex combination; the second
  uses [L6b] part 2.
* `W2 := ||Σ w_s v_s|| ≤ min(TV·diam{v_s : s≤t}, min_j Σ p_s ρ_s ||v_s − v_j||, Σ p_s ρ_s ||v_s − o||)`.
  * Since `Σ w = 0`, we have `Σ w_s v_s = Σ w_s (v_s − c)` for every centre `c`.
  * Splitting `w` into its positive and negative parts, each of mass `TV`, gives `Σ w_s v_s = TV(v̄+ − v̄−)`, with
    `v̄±` in the convex hull of `{v_s}`. A convex hull has the same diameter as its point set.
* `W3 := ||Σ p_s dv_s|| ≤ min(Σ p_s ε_v,s, ||W~_v|| Σ p_s e_s + ||Σ p_s qv_s||)`.
* `W4 := ||Σ w_s v~_s|| ≤ min(TV(diam + 2 max_s ε_v,s), min_j Σ_s p_s ρ_s(||v_s − v_j|| + ε_v,s + ε_v,j))`.
  * This uses `||v~_s − v~_j|| ≤ ||v_s − v_j|| + ε_v,s + ε_v,j`.

**Conclusion.** `||o~ − o|| ≤ min(W1 + W2, W3 + W4)`, combined with [L7c] and [L7d]. ∎ (each step is the triangle
inequality or the identities above)

## [L7c] First-order form of the softmax term, with rigorous remainder

**Statement.** Let `φ(y) = e^y − 1 − y` and `ξ_s = β_s + max(Λ+, Λ−)`. Then:
1. `Σ w_s v_s = Σ p_s δ_s (v_s − o) + Σ p_s rem_s (v_s − o)`, with `|rem_s| ≤ φ(ξ_s)`.
2. Inserting [L5](b), `δ_s = c_ts + (a_ts·dn_s + b_ts·dn_t)/sqrt(d_h) + (dq·dk)/sqrt(d_h)`, gives
   `||Σ w_s v_s|| ≤ ||Σ p_s c_ts(v_s − o)|| + Σ p_s ||v_s − o|| ||a_ts|| e_s/sqrt(d_h) + ||M_t|| e_t
     + Σ p_s ||v_s − o|| ε_q ε_k,s/sqrt(d_h) + Σ p_s ||v_s − o|| φ(ξ_s)`,
   where `M_t = Σ_s p_s (v_s − o)(b_ts)ᵀ/sqrt(d_h)` and `c_ts = (q_t·R_s qk_s + (R_t qq_t)·k_s)/sqrt(d_h)`.

**Proof.**
1. `w_s = p_s(r_s − 1)` with `r_s = e^{x_s}` and `x_s = δ_s − Λ`. Write `e^{x} − 1 = x + rem(x)`.
2. Then `Σ w_s(v_s − o) = Σ p_s δ_s (v_s − o) − Λ Σ p_s(v_s − o) + Σ p_s rem_s (v_s − o)`. The middle sum vanishes
   because `Σ p_s(v_s − o) = o − o = 0`.
3. By [L6b], `|x_s| ≤ ξ_s`. For `x ≥ 0`, `0 ≤ rem(x) = φ(x) ≤ φ(ξ)`. For `x < 0`, `0 ≤ rem(x) ≤ x²/2 ≤ φ(|x|)`.
4. The linear part splits into the exact constants `c`, the key side (one independent ball per `s`), the query side
   (one ball `dn_t`, a single matrix `M_t`) and the second-order `dq·dk` term. Bound each with the triangle
   inequality and the operator norm. ∎

## [L7d] Value term, first-order form

**Statement.**
`||Σ p~_s dv_s|| ≤ ||W~_v|| Σ p_s e_s + ||Σ p_s qv_s|| + Σ p_s ρ_s ε_v,s`.

**Proof.** `Σ p~_s dv_s = Σ p_s (W~_v dn_s + qv_s) + Σ w_s dv_s`, and `|w_s| ≤ p_s ρ_s` by [L6b]. ∎

## [L8] Heads, concatenation, output projection

**Statement.** Let `ocat = [o¹;…;o^H]` and `out = W_o ocat + b_o`. If `||do^h|| ≤ D_h`, then
`||out~ − out|| ≤ min(||W~_o|| sqrt(Σ_h D_h²), Σ_h ||W~_o^{(h)}|| D_h) + ||(W~_o − W_o) ocat + Δb_o||`,
where `W_o^{(h)}` is the column block of head `h`.

**Proof.** `||docat||² = Σ_h ||do^h||²`. Then apply [L1], or apply the triangle inequality to
`W~_o docat = Σ_h W~_o^{(h)} do^h`. ∎

## [L8b] Attention sub-layer, Jacobian form

**Statement.** For each token `t`, `out~_t − out_t = Σ_{s≤t} J_ts dn_s + K_t + Rem_t`, where:
* `J_ts = Σ_h W~_o^{(h)} [ p_ts W~_v^{g(h)} + p_ts (v_s − o_t) a_tsᵀ/sqrt(d_h) + 1[s=t] M_t ]`, where `p`, `v`, `o`,
  `a` and `M` are the head-`h` quantities.
* `K_t = Σ_h W~_o^{(h)} [Σ_s p_ts qv_s + Σ_s p_ts c_ts (v_s − o_t)] + (W~_o − W_o) ocat_t + Δb_o` is an exact
  vector.
* `||Rem_t|| ≤ min(||W~_o|| sqrt(Σ_h r_h²), Σ_h ||W~_o^{(h)}|| r_h)`, with
  `r_h = Σ_s p_s ρ_s ε_v,s + Σ_s p_s ||v_s − o|| ε_q ε_k,s/sqrt(d_h) + Σ_s p_s ||v_s − o|| φ(ξ_s)`.

Hence `||out~_t − out_t|| ≤ min(Σ_s ||J_ts|| e_s, ||[J_t1 … J_tT]|| ||e||, ||[J_t1 e_1 … J_tT e_T]|| sqrt(t+1))
+ ||K_t|| + ||Rem_t||`.

**Proof.**
1. Start from `o~ − o = Σ p_s dv_s + Σ w_s dv_s + Σ w_s (v_s − o)`, which combines (a) with
   `p~ = p + w` and `Σ w = 0`.
2. Expand `dv_s = W~_v dn_s + qv_s`, and expand `Σ w_s(v_s − o)` by [L7c].
3. Collect the terms that are linear in `dn` into `J`, the exact constants into `K`, and the rest into `Rem`. Then
   apply `W~_o` [L8].
4. The three first-order bounds are:
   * the triangle inequality;
   * the operator norm of the stacked map, since `||[dn_s]_s|| ≤ ||e||`;
   * the operator norm after scaling by `e_s`, since `||[dn_s/e_s]_s|| ≤ sqrt(#{s ≤ t})`. ∎

**Note.** The first-order part is exactly the Jacobian of the quantized attention sub-layer at the clean point. Its
sup over the product of balls is attained when the top singular directions align. Only `Rem` is second order.

## [L9] SiLU facts

**Statement.** Let `silu(x) = xσ(x)`. Then:
1. `|silu(x)| ≤ |x|`.
2. `silu'(x) = σ(1 + x(1 − σ))`.
3. `silu''(x) = σ(1 − σ)(2 − x tanh(x/2))`.
4. `silu'` is decreasing on `(−∞, −x*]`, increasing on `[−x*, x*]` and decreasing on `[x*, ∞)`, where
   `x* tanh(x*/2) = 2`, `x* = 2.39935728…`.
5. `silu'(x) + silu'(−x) = 1`.
6. `max silu' = silu'(x*) = 1.0998393…` and `min silu' = −0.0998393…`, so `sup|silu'| ≤ c := 1.09984`.
7. On an interval `[lo, hi]`, the range of `silu'` is attained at the endpoints or at `±x*` if contained.

**Proof.**
1. `σ ∈ (0, 1)`.
2. `silu' = σ + xσ(1 − σ)`, and `silu'' = σ(1−σ)(2 + x(1 − 2σ))` with `1 − 2σ(x) = −tanh(x/2)`.
3. `x tanh(x/2)` is even and strictly increasing on `[0, ∞)` from 0 to ∞. So `2 − x tanh(x/2)` has exactly the two
   roots `±x*`, which gives the monotonicity pattern in part 4.
4. `silu(x) − silu(−x) = xσ(x) + xσ(−x) = x`. Differentiating gives part 5.
5. The limits are `silu'(−∞) = 0` and `silu'(∞) = 1`. Evaluating at `x*` (mpmath, 30 digits: `silu'(x*) = 1.0998393201288669…`) gives the extrema;
   `c` is rounded up.
6. Part 7 follows from part 4.

The code uses the constant `X_STAR = 2.3993573194`, which is within 4e-8 of `x*` (mpmath: 2.399357280515…), and tests membership of `±x*` with a slack of `1e-6` > 4e-8. When in doubt, it uses the global extrema `±c`-bounds,
which are always valid. ∎

## [L10] SwiGLU MLP bound

**Setting.**
* Exact input-side quantities: `q_g = (W~_g − W_g)n + Δb_g` and `q_u = (W~_u − W_u)n + Δb_u`.
* `da = W~_g dn + q_g` and `db = W~_u dn + q_u`, with `||dn|| ≤ e`.
* Norm bounds: `||da|| ≤ α`, `||db|| ≤ β` [L1]. Coordinate bounds: `|da_i| ≤ α_i`, `|db_i| ≤ β_i` [L1r].
* `Δs = silu(a~) − silu(a) = κ ⊙ da`, where `κ_i = silu'(ξ_i)` for some `ξ_i` between `a_i` and `a~_i` (scalar
  mean-value theorem). Hence `κ_i ∈ [m_i, M_i]` = the range of `silu'` on `[a_i − α_i, a_i + α_i]` [L9], and
  `|κ_i| ≤ c`.

**Identities.**
* (A) `dh = silu(a~)⊙db + Δs⊙b`.
* (B) `dh = silu(a)⊙db + Δs⊙b~`.
* (C) `dh = silu(a)⊙db + Δs⊙b + Δs⊙db`.
* In every case `m~ − m = W~_d dh + (W~_d − W_d)h + Δb_d`.

**Bounds** (each valid; the code takes the minimum [R0]; `Q = ||(W~_d − W_d)h + Δb_d||`):
* **(A)** `||dh|| ≤ max_i min(|silu(a_i)| + cα, |a_i| + α)·β + c||b||_inf α`. This uses `|silu(a~_i)| ≤ |a~_i|`
  [L9] and `|da_i| ≤ α`.
* **(B)** `||dh|| ≤ ||silu(a)||_inf β + c(||b||_inf + β)α`.
* **(C)** `||dh|| ≤ ||diag(silu a)W~_u|| e + ||silu(a)⊙q_u|| + c(||diag(b)W~_g|| e + ||b⊙q_g||) + cαβ`. This uses
  `|Δs_i b_i| ≤ c|b_i da_i|` and `||Δs⊙db|| ≤ c||da|| ||db||_inf`.
* (A)–(C) are combined with `||m~ − m|| ≤ ||W~_d|| ||dh|| + Q`.
* **(D) path norms.**
  * `||W~_d(silu(a)⊙db)|| ≤ ||W~_d diag(silu a) W~_u|| e + ||W~_d(silu(a)⊙q_u)||`.
  * `||W~_d(Δs⊙b)|| ≤ min(||W~_d|| c(||diag(b)W~_g|| e + ||b⊙q_g||), c||W~_d diag(b)|| ||da||)`. The second form
    holds because `W~_d(Δs⊙b) = W~_d diag(b) diag(κ) da` and `||diag(κ)|| ≤ c`.
  * `||W~_d(Δs⊙db)|| ≤ ||W~_d|| cαβ`.
* **(E) interval slopes.** Write `κ = k0 + r` with `k0 = (m+M)/2` and `|r_i| ≤ ω_i = (M−m)/2`. Then
  * `||W~_d dh|| ≤ ||W~_d[diag(silu a)W~_u + diag(k0⊙b)W~_g]|| e + ||W~_d(silu(a)⊙q_u + k0⊙b⊙q_g)||`
    `+ ||W~_d diag(b⊙ω)|| ||da|| + ||W~_d|| min(||cm⊙α⊙β||, ||da|| max_i cm_i β_i)`,
  * where `cm_i = max(|m_i|, |M_i|)` and `||da|| ≤ min(α, ||(α_i)||)`.

**Proof of (E).**
* `diag(r⊙b) = diag(b⊙ω) diag(r/ω)` (with `0/0 := 0`), and `||diag(r/ω)|| ≤ 1`.
* `||Δs⊙db||² = Σ κ_i² da_i² db_i² ≤ Σ cm_i² α_i² β_i²`, and also `≤ max_i(cm_i²β_i²) ||da||²`. ∎

The first term of (E) is the clean-point Jacobian norm, evaluated at midpoint slopes; it is first-order exact.

## [L11] = [T1] Composition theorem

**Theorem [T1].** Assume A1–A4. Run the certificate:
1. `e ← ρ`.
2. For each block `l`:
   * apply [L3] (domain check) at `N1`, then [L3c]+[L2b]+([L5]–[L8b]) for attention, then [L2];
   * apply [L3] (domain check) at `N2`, then [L3c]+[L2b]+([L9]–[L10]) for the MLP, then [L2];
   * optionally take the minimum with the block split [L2c];
   * set `e ←` the result.
3. Finally apply [L3] with gain at `Nf`.

If every domain check passes, the returned vector `B` satisfies `||F_θ~(X~)_t − F_θ(X)_t|| ≤ B_t` for every token
`t`, every `θ~`, and every `X~` with `||X~_t − X_t|| ≤ ρ_t`. Otherwise the result is NOT_CERTIFIED.

**Proof.** Induction over sites.
* Hypothesis `H_k`: the true error at site `k` (residual stream, or normalised activations) is at most the
  computed bound `e^{(k)}`, token-wise.
* `H_0` is the input assumption.
* Each lemma has the form "if the input errors are at most `e^{(k)}` (token-wise), then the output error is at most
  `B(e^{(k)})`". It uses only clean or clean-point-quantized activations, which are known, and the hypothesis
  `||dn_s|| ≤ e_s`. It never uses the actual perturbation.
* Hence `H_k ⇒ H_{k+1}`. Monotonicity of `B` in `e` is not needed, because the hypothesis is used directly.
* The domain checks are exactly the hypotheses of [L3].
* Taking minima of valid candidates is valid [R0]. ∎

**No global guarantee.** All constants depend on the clean activations at `X`. The theorem is silent about other
inputs.

## [L12] Numerical evaluation

**Statement.** [T1] is a statement in exact arithmetic about the exact model.

**How the implementation evaluates it.**
* The model and the certificate are evaluated in float64.
* Spectral norms use `sqrt(λ_max(G))` of the smaller Gram matrix with a symmetric eigensolver, which is backward
  stable with relative error about 1e-15. A `+1e-300` inside square roots only biases norms upwards.
* A violation is declared when `err > bound·(1 + 1e-9) + 1e-12`. This tolerance is 6 orders of magnitude above the
  float64 error of both sides at these sizes.

**Not covered.** The rounding of fp16/bf16 deployment kernels is NOT covered. C01 must either certify a float64
reference or add a rounding term per operation (for example `γ_n`-style bounds).
