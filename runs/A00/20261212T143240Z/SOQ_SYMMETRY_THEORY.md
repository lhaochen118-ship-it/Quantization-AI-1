# SOQ symmetry theory (A00)

Notation: linear y = W x, W in R^(out x in). Groupwise quantization (GPTQ/AWQ convention) assigns one (scale, zero)
to each (row r, group G_k = columns [k g, (k+1) g)). Permutation matrices P are orthogonal, P^T = P^-1.

## S1 Hidden-channel permutation of an MLP (TC-A00-01)
f(x) = W2 s(W1 x + b1) + b2 with elementwise s. For permutation P: s(P z) = P s(z) (elementwise maps commute with
permutations). Hence (W2 P^T) s(P W1 x + P b1) = W2 P^T P s(W1 x + b1) = f(x). Exact. Numerically: max diff
4.97e-14 (float64); control without inverse: 2.02e+02.

## S2 Gated MLP (SwiGLU) (TC-A00-02)
f(x) = W_d (silu(W_g x) * (W_u x)). Elementwise product commutes with a *shared* P: (P a)*(P b) = P (a*b).
So (W_d P^T, P W_g, P W_u) is exact; independent P_g != P_u is not (control maxdiff 1.24e+03).

## S3 Attention heads (TC-A00-03)
MHA output = W_o concat_h(Attn(Q_h, K_h, V_h)). A head permutation pi applied jointly to the row blocks of W_q, W_k,
W_v and the column blocks of W_o is exact (heads are independent and the concat is permuted then undone). Inside a
head, the value dimension can be permuted with the matching o_proj columns (V_h P, W_o blockdiag(P^T)). Exact:
5.68e-14; V-dim 4.26e-14; Q-only control 2.11e+02.

## S4 GQA and RoPE (TC-A00-04)
With n_kv KV heads each shared by a fixed group of n_h/n_kv query heads, a valid permutation must (i) permute KV heads
by sigma and move the corresponding query groups to sigma's positions, (ii) optionally permute query heads within a
group; o_proj column blocks follow the query permutation. Valid: 1.14e-13; KV-only
2.62e+02 and cross-group 1.67e+02 are rejected.
RoPE pairs dims (i, i+dh/2) with frequency theta_i, distinct per i. score = q^T R_(n-m) k with R block-rotations;
a dim permutation P is admissible only if P^T R_t P = R_t for all t, which forces P = I on Q/K dims (distinct
frequencies; swapping within a pair flips the rotation sign). Measured: intra-head Q/K permutation under RoPE breaks
the function (1.68e+02) but is exact without RoPE
(7.11e-14). A per-pair 2x2 rotation applied to both Q and K commutes with
RoPE (2-D rotations commute) and is exact (3.62e-13) — a continuous symmetry,
outside the permutation-only SOQ scope (close to rotation-based prior art; see Z01).

## S5 Which symmetries move quantization groups (TC-A00-05)
Groups run along a layer's INPUT axis. A hidden permutation P permutes ROWS of W_g, W_u (output axis): each row's
groups are untouched, so the total error is identical (equivariant) — measured max |delta| =
9.09e-13. It permutes COLUMNS of W_d (input axis)
-> changes which hidden channels share a scale -> changes error. Same for head/V-dim permutations on W_o columns.
Synthetic W4 g128 results (RTN, squared error):
- iid Gaussian W_d: identity 2633; 32 random perms min/median/max 2630/2640/2650; norm-sorted 2619 (-0.5%).
- heterogeneous column magnitudes (log-normal sigma=1): identity 5.794e+04; random min/median/max 5.493e+04/5.735e+04/5.842e+04; norm-sorted 3.548e+04 (-38.8%).
No inference op is added: the permutation is absorbed into stored weights (W_g, W_u rows and W_d columns are simply
stored in the new order); bytes are unchanged.

## Caveats (carry into A01/A02/Z04)
- Weight-space MSE is a proxy; GPTQ error-feedback and activation-aware objectives may absorb much of the gain.
- Grouping channels by magnitude is closely related to reorder-based methods (e.g. RPTQ / channel reordering with
  act-order); novelty must be settled in Z01/Z04 before GPU spend.
- The effect size depends on real weight/activation heterogeneity, which this toy does not establish.
