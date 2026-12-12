# A02 — SOQ bounded symmetry-orbit search: PREREGISTRATION (frozen before any A02 measurement)

Version A02-PREREG-1.0, written 2026-12-12 before Z03 results and before any A02 code ran on real data.
Inputs: A01 PASS (exact symmetries on Qwen2.5-0.5B; S-RES exact up to fp32 rounding in the HF norm),
Z04 PASS (SOQ GO-WITH-REVISION: retained mechanism = coupled global Π_res + per-layer Π_ffn with a structured
objective; kill criteria (a)-(d)). Z03 (G2) must PASS before this runs (harness/bytes parity).

## Model, quantizer, data
- Model: Qwen/Qwen2.5-0.5B (base), FP32 reference on T4; all 168 decoder linears quantized; embeddings/lm_head/norms FP.
- Quantizer: weight-only asymmetric min-max, **W4, g = 128 along the input axis**, fp16 scales, 4-bit zeros (Z03 format).
- Calibration (search + GPTQ): C4-en train shard 0, 128 x 2048 tokens, seeds s in {0, 1, 2} (seed = window sampling seed).
- Held-out: C4-en validation shard 0, first 32 x 2048 tokens (disjoint file). Never used for search or selection.
- Hessians H = E[x x^T] of each linear's input, from the **FP model** (non-sequential) for both calib and held-out.

## Symmetry scope (from A01; only those that move group boundaries at g = 128)
- Π_ffn (per layer): permutes down_proj input columns (and gate/up rows -> no effect on their groups).
- Π_res (one global permutation of the 896-d residual stream): permutes input columns of q, k, v, gate, up in all 24
  layers (RMSNorm gammas and tied embedding follow; exact up to fp32 rounding, see A01).
- Not tested (declared): whole-head o_proj permutations (head_dim 64 < g; would move o_proj groups) — out of scope.

## Proxy objective (used by all searched arms, identical)
J(P) = Σ_consumers tr(D H_cal D^T), D = W - RTN_W4g128(W permuted by P) mapped back to original coordinates.

## Arms (equal proposal budget K for the searched arms)
- A0 identity.
- A1 random valid permutations: R = 8 independent draws per seed of (Π_res, Π_ffn) (report distribution; control = best-of-8 on held-out — conservative).
- A2 second-moment sort: Π_ffn = argsort(diag H_down, desc); Π_res = argsort(Σ_layers diag(H_attn_in)+diag(H_mlp_in), desc). (= GPTQ act-order absorbed / PermuQuant-style; kill criterion (b)).
- A3 InvarExplore-style: Π_ffn only (InvarExplore has no residual permutation), start identity; K_ffn proposals per layer, each = random reshuffle of 10 % of hidden channels; accept iff J decreases. (Deviation from InvarExplore, declared: our proxy J instead of its CE+MSE network loss, to equalise objective and cost; kill criterion (a)).
- A4 SOQ: start from A2; Π_res: K_res structured pair-swap proposals on the summed J over all 120 residual consumers; then Π_ffn per layer: K_ffn structured pair-swap proposals. Structured proposal: pick group a with probability ∝ its current J contribution, pick group b uniformly ≠ a, swap the channel of a with the largest column abs-max with the channel of b whose abs-max is closest to a's median; accept iff J decreases.
- A4f SOQ Π_ffn-only (attribution, not gating).
- Budgets: K_ffn = 256 proposals per layer, K_res = 2048 proposals. Wall time of each arm recorded.

## Final quantizers applied to each arm's permuted weights
- Q-RTN: RTN W4 g128.
- Q-GPTQ: GPTQ W4 g128 (damp 0.01, block 128), per linear with H_cal (non-sequential), no act-order.
- Q-AO: GPTQ with act-order + **static groups** (groups fixed in the stored order, quantization order by diag H) — same bytes.
- Q-AOg (reported only): GPTQ act-order with g_idx (groups follow act order; +int32 g_idx per column metadata bytes, so NOT byte-matched; descriptive).

## Primary metric (held-out)
S(arm, quantizer, seed) = Σ over 168 linears of tr(D H_val D^T) / tr(W H_val W^T) (relative held-out output error).
Paired improvement of A4 vs control C: Δ = 1 - S_A4/S_C. CI: 95 % bootstrap over linears (10 000 resamples) of the
ratio of sums, pooled over the 3 seeds (stratified by seed).

## PASS (all required) — otherwise stop SOQ (V0.2: "otherwise stop SOQ")
1. Under Q-RTN and under Q-GPTQ: A4 beats A0, best-of-8 A1, A2 and A3 with Δ > 0 and CI lower bound > 0, each seed Δ > 0.
2. Under Q-AO: A4 + Q-AO beats A0 + Q-AO with Δ > 0, CI lower bound > 0 (kill criterion (c)).
3. Bytes identical across A0-A4 (formula + serialized check on one linear per type).
4. Bounded search: A4 total search wall time ≤ 15 min per seed on T4.
5. TC-A02-05 group-axis ablation: applying A4's Π_ffn to gate/up rows only (unaffected axis) changes their RTN error by < 1e-6 relative (exact control), and the A4 gain is attributable to grouped axes.
Descriptive (not gating): wikitext-2 test perplexity of A0/A2/A4 under sequential GPTQ, seed 0; Q-AOg numbers;
kill criterion (d) (effect on top of QuaRot/SpinQuant) is NOT tested here — declared as a gap to report.
