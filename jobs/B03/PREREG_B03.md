# B03 preregistration — KCQ Bounded Native-Semantics Code Refinement (KCQ, wave 3, gate B3 — native benefit)

Written 2026-12-12, before any B03 run (the CPU smoke run is non-evidence and changes nothing here).
The same constants are frozen in `jobs/B03/run.py` (`PREREG`); run.py records the sha256 of this file in the manifest.

## Prerequisites (recorded, not re-decided)
- B02 gate B2 **PASS** with KCQ status `CONTINUE (RANKING_DISCREPANCY_DEMONSTRATED)`:
  `runs/B02/20261212T204939Z/gate_evidence.json` sha256 `a6fc85170cfacd173f3029bbeef95f4c712df810d718d49052ec91a2d517e7ea`.
  B02 TC-05: 24 trials, 2 top-1 disagreements, 1 real discrepancy, max regret 0.04 % of the best native score,
  mean Kendall tau_b 0.98. The native-vs-fake-quant signal is real but SMALL: B03 is designed so it can come out negative.
- Emulator: `jobs/B01/bnb_nf4_reference.py` (sha256 `b31908c2…b738`, B01 PASS, B02 bit-exact on sm_120).
- Harness: `qv02/lm.py` (Z03 PASS). Backend: bitsandbytes **0.51.0** installed offline exactly as B02
  (`jobs/B02/b02_lib.ensure_bnb`). Target: Kaggle RTX PRO 6000 Blackwell (sm_120). No GPU → `BLOCKED/NO_GPU`.

## Question
At *identical physical bytes* (same NF4 storage format, same stored quant_state), does choosing the 4-bit codes with
an objective scored by the bit-exact NATIVE inference-path math (K2) give a better native-kernel model than the
otherwise identical refinement scored with fake-quant math (K1) and than bitsandbytes' own quantization (K0)?

## Fixed setup
- Model `Qwen__Qwen2.5-0.5B` (`qv02.lm.find_dir`), loaded in **bfloat16** (the model's own dtype), eager attention.
  All 168 decoder linears (24 layers × q,k,v,o,gate,up,down) are quantized; embeddings / tied lm_head / norms stay bf16.
- Storage: bnb NF4, blocksize 64, `compress_statistics=True` (bnb `Linear4bit` default: 8-bit nested absmax,
  state2 blocksize 256), `quant_storage=uint8`, compute dtype bf16. K0's quant_state (absmax codes, state2 absmax,
  state2 code, offset) is produced by native `quantize_4bit` and **shared bit-identically by every arm**; arms differ
  only in the packed 4-bit code bytes.
- Native evaluation path (bnb 0.51.0 CUDA dispatch): ppl windows have M = 2048 > 1536 → `dequantize_4bit`
  (nested absmax reconstructed unfused: `FMUL.FTZ(code8[q8], absmax2) + offset`) → `F.linear` (cuBLAS, bf16).
  Exact native weight of code c in block b: `w_nat = RN_bf16(FMUL.FTZ(lut_f32[c], s_unfused[b]))`.
  Decode (M = 1) uses the fused SIMT kernel (scale by one FFMA); it is verified (TC-03) and timed (TC-05), not optimized.
- Calibration (same for all arms): `qv02.lm.c4_calibration(tok, n=128, seqlen=2048, seed=0)` (c4 train shard 0,
  = Z03). If the c4 *train* shard is absent the run is BLOCKED (no fallback to the validation shard: it is an eval set).
  Per input group g (q/k/v share one input, gate/up share one), `H_g = (1/T) Σ_t x_t x_tᵀ` in fp64 from the inputs
  of the **unquantized bf16 model** (one pass, non-sequential), no damping. The H set is computed once and its sha256
  recorded; every arm uses the same objects.

## Arms (all start from K0's codes; same H, same order, same budget, same acceptance rule)
- **K0** — bitsandbytes' own NF4 quantization (native `quantize_4bit`, round-to-nearest w.r.t. the fp32 absmax).
- **K1 (control, fake-quant scoring)** — table `w_fq(c,b) = fp32(lut_f32[c] · s_unfused[b])` (the stored scale,
  fp32 product, no bf16 rounding, no FTZ), objective in fp64. A competent fake-quant pipeline that reads the stored state.
- **K2 (treatment, native scoring)** — table `w_nat(c,b)` above, computed with the B01 emulator; every (block, code)
  entry of the table is checked bit-for-bit against native `dequantize_4bit` before use (TC-02).
- **K1n (secondary, diagnostic only, never gating)** — naive fake-quant: `fp32(lut_f32[c] · absmax_fp32[b])` with the
  pre-double-quantization absmax (ignores the storage's nested scale).

## Refinement procedure (one fixed proposal budget)
Per linear (rows sharing an H are processed together; rows are independent), objective under arm table T:
`f(C) = Σ_rows (T[C] − W) H (T[C] − W)ᵀ`, W = the bf16 weight. Cyclic coordinate descent:
- **S = 8 sweeps**; within a sweep columns k = 0..K−1 in ascending order (lazy block updates of 128 columns);
  at column k, for all rows at once, every one of the 16 codes is a proposal; Δ = 2δ·G[r,k] + δ²·H[k,k]
  (G = (T[C] − W)H, fp64); the best code is accepted iff Δ < 0 (ties → lowest code; Δ = 0 keeps the current code).
- After each sweep G and f are recomputed exactly from the codes (fp64); a row whose exact objective is higher than at
  the start of the sweep is reverted to its start-of-sweep codes (counted and reported).
- Budget per arm: S × 357,826,560 element visits × 16 codes (identical for K1, K2, K1n; counted and checked).
- No early stopping, no hyperparameter search, no other variants.

## Evaluation (native kernel, GPU)
- wikitext-2-raw test: all 146 non-overlapping 2048-token windows; C4 validation: first 128 × 2048 tokens (Z03 protocol).
  Per window: mean token NLL and top-1 next-token accuracy (the **held-out task metric**: no downstream task datasets
  are staged on the offline RTX kernels — recorded as a limitation).
- Paired bootstrap over windows (per dataset): 10,000 resamples, seed 20261214, percentile 95 % CI of the mean
  per-window difference.
- FP bf16 reference model evaluated with the same protocol (diagnostic).
- Deployment (TC-05, same device, all arm models resident, round-robin order rotated every repetition):
  physical bytes (packed + quant_state tensors, and serialized state_dict size), peak memory above the resident
  baseline during one prefill, prefill latency (1 × 2048 tokens; 3 warmup + 30 reps), decode latency (128-token
  prompt + 64 greedy steps with KV cache, ms/token; 2 warmup + 10 reps), throughput = tokens/s.
  Paired bootstrap (10,000, seed 20261215) over repetitions.

## Test cases → criteria
- **TC-B03-01 matched baselines**: K0 (supported bnb baseline) vs K1/K2 (H-aware refinement): every arm's packed
  byte count equals K0's; every quant_state tensor bit-identical to K0's; total physical bytes equal; one H set
  (sha256) and one calibration tensor (sha256) used by all refinement arms.
- **TC-B03-02 bounded refinement**: proposal counts equal the preregistered budget for every refinement arm;
  per-linear exact own-objective is non-increasing over sweeps and final ≤ K0; K2's table equals native
  dequantization for every (block, code) (bitwise); every final candidate of every arm is re-evaluated under the
  bit-accurate emulator's native objective (layer-proxy table reported).
- **TC-B03-03 native execution confirmation**: (a) native `dequantize_4bit` of every serialized linear of every arm
  equals the emulator bitwise (tolerance 0); (b) native SIMT `gemm_4bit` (M ∈ {1, 3}, real calibration rows,
  layers {0, 12, 23} × 7 linears, all arms) equals the emulator (`gemm_simt`, fused nested scale) bitwise;
  (c) end-to-end logits of each native bnb model on window 0 equal those of the same model with nn.Linear weights set
  to the emulator's dequantized weights (same cuBLAS call): declared tolerance 0 (bitwise).
- **TC-B03-04 model quality**: ppl / NLL and top-1 accuracy measured on both datasets for all arms, paired CIs
  computed. Layer-proxy improvements alone can never pass.
- **TC-B03-05 deployment Pareto**: bytes, peak memory, prefill/decode latency and throughput measured on the same
  device for all arms. Only measured improvements may be claimed.

## Gate B3 decision rule
- QUALITY_GAIN iff for **both** datasets and **both** comparators X ∈ {K1, K0}: CI95_upper(mean ΔNLL(K2 − X)) < 0,
  and the task metric is not significantly worse: NOT (CI95_upper(Δacc(K2 − X)) < 0).
- PARETO_GAIN iff bytes(K2) ≤ bytes(X) and, for prefill or for decode, mean paired latency difference (K2 − X)
  ≤ −2 % of X's mean with CI95_upper < 0, for both X ∈ {K1, K0}, and quality not significantly worse
  (CI95_lower(ΔNLL(K2 − X)) ≤ 0 on both datasets).
- **PASS** iff ENV ∧ TC-01 ∧ TC-02 ∧ TC-03 ∧ TC-04 measured ∧ TC-05 measured ∧ CPU tests ∧ (QUALITY_GAIN ∨ PARETO_GAIN).
- Engineering criteria pass but no gain → **FAIL**, classification **`KCQ_ENGINEERING_PARITY_FINDING`**
  ("KCQ remains an engineering parity finding"). Engineering criteria fail → **FAIL**, `HARNESS_OR_CONTRACT_FAILURE`
  (no KCQ conclusion). No GPU / no wheel / wrong bnb / missing model or data → **BLOCKED**.
- Secondary (reported, never gating): K1 vs K0, K2 vs K1n, K1 vs K1n, per-linear proxy objectives, code-change rates.
- Exit code is not evidence. One transient infrastructure retry allowed; no scientific retries, no sweeps.

## Compute budget (estimate for RTX PRO 6000; decided here, not after results)
setup + bnb + model ≈ 2 min; FP reference eval ≈ 1 min; H capture (128 × 2048) ≈ 1 min; refinement 3 arms × 8 sweeps
× ≈ 181k column steps × ≈ 0.12–0.25 ms ≈ 9–18 min; TC-03 ≈ 2 min; eval 4 arms × 274 windows ≈ 3 min; latency ≈ 2 min.
Total ≈ 20–30 min (< 2 h cap).

## Smoke (`--smoke` / `QV02_SMOKE=1`, CPU, `runs/B03_SMOKE/`, NON-EVIDENCE)
Model `Qwen__Qwen2.5-0.5B` if staged, else `Qwen__Qwen2.5-0.5B-Instruct`, else a synthetic 2-layer Qwen2 (labelled);
data falls back to deterministic synthetic tokens if wikitext/C4 are absent; refine layer 0 only with S = 1;
calibration 4 × 128; eval seqlen 128, 4 windows per dataset; bootstrap 1,000; latency 3 / 2 reps. bitsandbytes'
CPU backend (not the CUDA kernel) or, if unavailable, the emulator stands in for "native". The gate is always BLOCKED.
