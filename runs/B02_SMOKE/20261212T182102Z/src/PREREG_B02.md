# B02 preregistration — Bit-Accurate Emulator vs Native Kernel Parity (KCQ, wave 2, gate B2)

Written 2026-12-12, before any B02 run (the CPU smoke run is non-evidence and does not change anything here).
The same constants are in `jobs/B02/run.py` (`PREREG`); run.py records the sha256 of this file in the manifest.

## Backend under test
bitsandbytes **0.51.0** NF4, blocksize 64, CUDA (wheel installed offline: first match of
`glob('/kaggle/input/**/wheels/bitsandbytes-*.whl', recursive=True)`, `pip install --no-index --no-deps`).
Contract = B01 PASS run `runs/B01/20261212T163445Z/native_kernel_contract.json` (+ `contract_variants/`), copied to
`jobs/B02/b01_contract/` and sha256-checked against B01's `gate_evidence.json`. Emulator = `jobs/B01/bnb_nf4_reference.py`
(sha256-checked against B01's `src/`). Target: Kaggle RTX PRO 6000 Blackwell Server Edition (sm_120).

## Emulator modes
- **HW** (primary when available): reference with the reciprocal taken from the GPU's `rcp.approx.ftz.f32`
  (Triton inline PTX, `jobs/B01/gpu_contract_tests.hw_rcp`). Criterion: bit-exact.
- **RN** (model): correctly rounded reciprocal. Mismatches are explained only if inside the ±1-ulp reciprocal
  ambiguity set (`nf4_rcp_ambiguity`) and, when HW is available, the HW emulator matches native at that element.
- Alternative models (informative, never the gate emulator): fp64-parsed threshold literals; exact-midpoint
  (nearest-codebook) encoder; fake-quant fp32 GEMM (dequantize weights once, fp32 matmul, cast).

## Mismatch classification (every mismatch gets exactly one class)
- `EXPLAINED` — a named field of the B01 contract (JSON pointer that must resolve in the contract file) accounts for
  it, and the contract-exact emulator matches native at that element.
- `EXPLAINED_UB` — the element lies in a block / row whose inputs are non-finite (or whose fp16 scale overflows),
  where the contract declares `/nonfinite_policy/nan_weight` or `/inf_weight` = UB.
- `OUT_OF_PRIMARY_SCOPE` — shape outside the primary SIMT contract (M > 3: `/tiling/tile_m`; K % 64 != 0:
  `/padding/rule`); accepted only if inside the GT-PATH tolerance bound `|A||W|(K·2^-23 + 2^-8)` vs fp64.
- `UNEXPLAINED` — everything else (including emulator mismatches with no contract field, failed B01 GT tests with no
  B02 counterpart, and contract-pointer references that do not resolve).
NaNs compare equal to NaNs (payload/sign not part of the contract); all other values compare bitwise.

## Test cases (fixed sizes; full mode / smoke mode)
- **TC-B02-01 random arithmetic**: seed 20261212. quantize_4bit + dequantize_4bit on 2^24 (+33 tail) elements per input
  dtype fp16/bf16/fp32 (smoke 2^16), mixture of 7 fixed distributions; the B01 GT input sets; SIMT gemm_4bit on
  Qwen2.5-0.5B shapes N×K ∈ {896×896, 128×896, 4864×896, 896×4864}, M ∈ {1,2,3}, fp16/bf16, nested ∈ {F,T},
  bias ∈ {F,T} (smoke: 2 shapes, M=1). "Integer accumulations" do not exist in this contract
  (`/activation_quantization/enabled=false`, `/accumulation/accumulator_dtype=FP32`); the corresponding check is the
  bitwise fp32-accumulated, fp16/bf16-cast GEMM output.
- **TC-B02-02 rounding ties**: NF4 threshold vectors (exactly on, ±1, ±2 ulp, 7 absmax values) and their negations;
  fp64-vs-direct literal discriminators; dequantize ties (absmax exactly halfway between adjacent fp16/bf16 values,
  ±1 fp32 ulp, both signs of codebook); SIMT product ties (|a·w| exactly halfway / ±1 fp32 ulp, both signs),
  scale-cast ties and fp32→fp16/bf16 output-cast ties (two-term sums and bias).
- **TC-B02-03 saturation/overflow**: B01 special-value blocks; extreme absmax blocks (FLT_MAX … fp32 subnormal) per
  dtype; ±absmax saturation blocks; dequantize with extreme absmax; SIMT with fp16-overflowing scales, overflowing
  products, overflowing fp32→fp16 output cast, +inf + -inf accumulation, NaN activations.
- **TC-B02-04 packing/tiles**: numel ∈ {1,2,63,64,65,127,128,129,511,512,513,1023,1024,1025,4095,4096,4097,16481} and
  2-D [3,21],[7,63],[5,65],[129,64] for all dtypes (packed bytes incl. odd tail nibble, absmax, dequantized values);
  SIMT gemm N ∈ {1,3,4,5,8,9,129} × K ∈ {64,960,1024,1088,2048,2112} × M ∈ {1,3} × fp16/bf16; above tile_m
  M ∈ {4,5,8} and K % 64 != 0 (K ∈ {32, 96}) as OUT_OF_PRIMARY_SCOPE tolerance diagnostics.
- **TC-B02-05 candidate ranking** (fp16 primary SIMT decode path):
  - Model `Qwen__Qwen2.5-0.5B` (qv02.lm.find_dir), layers {0, 12, 23} × {self_attn.q_proj (bias), mlp.down_proj};
    calibration `qv02.lm.c4_calibration(tok, n=4, seqlen=256, seed=0)` = 1024 tokens; layer inputs captured from the
    fp32 model and cast to fp16. (If the c4 train shard is absent, the run records the deviation and uses the c4
    validation shard with the same sampler.) Smoke: layer 0, q_proj only, 2 sequences × 64 tokens, 2 trials, P = 4.
  - Weight W16 = fp16(weight); base codes/absmax = native `quantize_4bit` (checked against the emulator).
  - Trials: 4 per linear (24 total); trial = (row n, block b) drawn with `torch.Generator().manual_seed(20261213 +
    100·layer + linear_index)`. Inside the block, the P = 6 positions with the smallest distance of the normalized
    value v = x·rcp(absmax) to the midpoint between the encoder's code and its second-nearest code (ties → lower
    index). Candidate set = all 2^6 = 64 assignments {nearest, second-nearest} of those positions (index 0 = base).
  - Reference Y_ref = X16·W16ᵀ (+bias) in fp64. Scores = Σ_tokens (Y − Y_ref)² for (a) fake-quant: fp32 dequant
    weights lut_f32[c]·absmax, matmul in fp64 (+bias), and (b) native emulator: `gemm_simt` fp16 output.
    Every native-emulator output is verified bitwise against `torch.ops.bitsandbytes.gemm_4bit` (M ≤ 3 chunks).
    Control (diagnostic only): fake-quant with fp32 matmul.
  - Metrics per trial: Kendall τ_b, top-1 agreement (argmin, ties → lowest index), pairwise reversals,
    native regret = S_nat[top1_fq] − S_nat[top1_nat], regret / (max S_nat − min S_nat).
  - **Real ranking discrepancy** (preregistered): a trial with top1_fq ≠ top1_nat AND regret ≥ 0.01·(native score
    spread) AND all of that trial's native-emulator outputs verified bitwise against the native kernel.
  - Classification: ≥ 1 real discrepancy → `RANKING_DISCREPANCY_DEMONSTRATED` (KCQ method claim may continue);
    otherwise `PARITY_ONLY_ENGINEERING` → the gate decision states that the KCQ method claim stops.

## Gate B2
PASS iff the native backend ran on the target GPU (bnb 0.51.0, contract hashes verified) AND each of TC-B02-01..04 has
comparisons executed and zero `UNEXPLAINED` mismatches AND TC-B02-05's native scores are bitwise verified and it is
classified AND no B01 GT test failure remains unexplained. BLOCKED if no GPU (`NO_GPU`), no wheel, wrong bnb version, or
the native kernel cannot run on the device. FAIL otherwise. Exit code is not evidence. No retries / sweeps beyond this.
