# B01 — Native Kernel Arithmetic Contract (bitsandbytes 0.51.0 NF4/bs64, CUDA) — gate B1: **PASS**

Run dir: `runs/B01/20261212T163445Z` · job W1-05 · wave 1 · track KCQ · CPU only · 2026-12-12T16:35:40Z

## Question
Which exact arithmetic, rounding, packing and execution order does a real 4-bit backend implement, so that KCQ can be bit-faithful to it?

## Scope and honesty statement
- Backend: bitsandbytes **0.51.0** (tag → `29e6264c971d7da0f1737466eab600a4d7e8ce49`), NF4, blocksize 64, CUDA build in the PyPI wheel (sha256 `9ba3e1fdb5744408…`).
- **Primary contract** (`native_kernel_contract.json`): `Linear4bit` inference with fp16 activations and M = rows(A) ≤ 3 (C dispatch always selects the fused SIMT kernel), compress_statistics=False, K % 64 == 0. Variants (`contract_variants/`): nested absmax, bf16, sm80 MMA, sm75 MMA, dequant+cuBLAS fallback.
- Evidence = pinned source (file:line permalinks) + static checks on the SASS that ships in the wheel. **No CUDA kernel was executed** (no GPU in this job). Status is `EXTRACTED`, not `VERIFIED`; runtime-dependent fields name pending tests in `gpu_contract_tests.py` (run on Kaggle in B02 or a follow-up).
- The CPU/default backend of the same wheel was executed and compared with the reference; it is a different implementation and is reported only as such.

## Criteria

| id | passed | criterion |
|---|---|---|
| TC-B01-01 | yes | provenance: pinned clone == tag 0.51.0 == recorded sha; every citation resolves to a file:line permalink at that sha; every primary-contract field links to pinned source; build flags / compiler / archs pinned (CMake + CI + wheel SASS); all referenced SASS checks pass |
| TC-B01-02 | yes | rounding/scale semantics: every primary field carries an explicit basis label (STATED_IN_SOURCE / INFERRED_FROM_CITED / NOT_APPLICABLE / OBSERVED_ON_TARGET / UNKNOWN); no rounding/scale/zero-point/codebook field is UNKNOWN or spec-only; threshold literals match the shipped SASS; CPU tests of the rounding model pass |
| TC-B01-03 | yes | accumulator/saturation/non-finite/output-cast fields are source-backed AND testable (a passing CPU test, a passing SASS check or a defined GPU test); SIMT accumulation order emulated and cross-checked by two independent implementations |
| TC-B01-04 | yes | byte + execution semantics of the primary path complete: no UNKNOWN in packing/grouping/padding/tiling/alignment/metadata/op-order/epilogue fields (N/A allowed); packing/tail tests pass; other dispatch paths have their own contract files with UNKNOWNs explicitly listed |
| TC-B01-05 | yes | no native-kernel claim without a real backend run: contract status EXTRACTED (not VERIFIED), native_available_on_target false here, every runtime-dependent field names a pending GPU test, GPU tests defined; software-only scope = bnb_nf4_reference.py |
| SCHEMA | yes | native_kernel_contract.json and all variant contracts validate against the B00 schema |
| ALL_TESTS | yes | every CPU test passes (no failures/errors/skips) |

## Measured
- Primary fields: 104; basis counts {'STATED_IN_SOURCE': 57, 'INFERRED_FROM_CITED': 28, 'NOT_APPLICABLE': 18, 'OBSERVED_ON_TARGET': 1}; fields without a source link: []; UNKNOWN (not N/A): [].
- Citations resolved: 91, unresolved: []; unresolved evidence tokens: none.
- SASS checks: {'SASS_ARCH_LIST': True, 'SASS_COMPILER_STRINGS': True, 'SASS_Q4_RCP': True, 'SASS_Q4_FTZ': True, 'SASS_Q4_THRESH': True, 'SASS_Q8': True, 'SASS_DQ4': True, 'SASS_SIMT_F16': True, 'SASS_SIMT_BF16': True}.
- CPU tests: 21 run, 0 failures, 0 errors, 0 skipped.
- Variant UNKNOWN fields (explicit): nested_dq_fp16_simt: 0 (); bf16_simt: 0 (); mma_sm80: 5 (/accumulation/product_dtype, /dequant/fused_multiply_add, /tiling/tile_k, /tiling/tile_m, /tiling/tile_n); mma_sm75_fp16: 4 (/accumulation/product_dtype, /dequant/fused_multiply_add, /tiling/tile_m, /tiling/tile_n); dequant_linear_fallback: 8 (/accumulation/accumulator_bits, /accumulation/accumulator_dtype, /accumulation/partial_sum_dtype, /accumulation/product_dtype, /accumulation/reduction_order, /accumulation/split_k…)
- GPU tests defined (pending): ['GT-DQ4', 'GT-ENV', 'GT-NEST', 'GT-PATH', 'GT-Q4', 'GT-RCP', 'GT-SIMT', 'GT-SPECIAL'].

## Contract summary (primary path, fp16)
1. **Quantize** (`kQuantizeBlockwiseSmall<half,64,NF4>`): x→fp32 (exact); absmax = NaN-ignoring max of FTZ|x| over the 64-block (zero padding of a partial last flat block participates); r = **MUFU.RCP(absmax)** (rcp.approx.ftz, ≤1 ulp, not IEEE); v = FMUL.FTZ(x, r); code = #{i : v > T_i} over 15 fp32 thresholds (strict >, ties → lower code, NaN → 0). absmax stored fp32.
2. **Pack**: byte j = code[2j]<<4 | code[2j+1] over the flat row-major [N,K] tensor, shape [(N·K+1)//2, 1]; odd tail low nibble = code of a padded 0 (7, or 0 if absmax = 0).
3. **Fused GEMM** (`gemm_4bit_simt<half,M>`): lut_f16 = RN(lut); s_f16 = RN(absmax); w = RN_f16(lut_f16·s_f16); p = RN_f16(a·w) (**products rounded to fp16**); lane l accumulates (p[2i]+p[2i+1]) in fp32 (FTZ) over its K-slices [g·1024+32l, +32); lanes combined by shfl_down 16,8,4,2,1; out = RN_f16(acc + float(bias)).
4. **dequantize_4bit / MMA / fallback**: w = RN_T(FMUL.FTZ(lut_f32, absmax_f32)) — a single rounding, so the fused SIMT weights (double rounding via fp16 scale) are **not** bit-identical to `dequantize_4bit` weights.
5. **Nested absmax**: fused kernels FFMA(code8[q], absmax2, offset) (one rounding) vs dequantize_4bit/fallback fp32 mul then torch add (two roundings).

## Findings that correct earlier notes
- 0.51.0 Linear4bit/matmul_4bit no longer calls `gemv_4bit` (`kgemm_4bit_inference_naive`) on CUDA; inference goes through `gemm_4bit` → fused SIMT (M≤3, M≤4 floor), MMA (sm75 fp16 / sm80+), or dequant+F.linear (M>1536, K%bs≠0, heuristic). The fp16 absmax cast now happens in the SIMT kernel (`broadcast_vec2`).
- Normalisation is x·(1/absmax), but the reciprocal is MUFU.RCP under `--use_fast_math`, not an IEEE reciprocal; all fp32 ops are FTZ.
- 4 of the 15 NF4 thresholds (T0, T8, T12, T14) round differently if the decimal literal is parsed via fp64 (double rounding) — the SASS immediates confirm the direct decimal→fp32 values. 4 thresholds (T1, T3, T4, T8) lie ½ ulp above the exact LUT midpoint, so the encoder is a threshold table, not exactly nearest-codebook.
- transformers 5.27.1 `BitsAndBytesConfig` defaults: bnb_4bit_use_double_quant=False, quant_type='fp4' (bnb's own Linear4bit/Params4bit default compress_statistics=True).

## CPU backend of the same wheel vs reference (NOT the CUDA kernel)

| case | n | code mismatch | threshold-literal attributed | non-finite/zero/subnormal blocks | tail | unattributed | absmax bit mismatch |
|---|---|---|---|---|---|---|---|
| random_normal:float32 | 19207 | 0 | 0 | 0 | 0 | 0 | 0 |
| nf4_boundary:float32 | 896 | 31 | 31 | 0 | 0 | 0 | 0 |
| special:float32 | 640 | 291 | 0 | 291 | 0 | 0 | 3 |
| b00_values:float32 | 2779 | 136 | 0 | 136 | 0 | 0 | 2 |
| random_normal:float16 | 19207 | 0 | 0 | 0 | 0 | 0 | 0 |
| nf4_boundary:float16 | 896 | 0 | 0 | 0 | 0 | 0 | 0 |
| special:float16 | 640 | 227 | 0 | 227 | 0 | 0 | 2 |
| b00_values:float16 | 2779 | 165 | 0 | 165 | 0 | 0 | 2 |
| random_normal:bfloat16 | 19207 | 0 | 0 | 0 | 0 | 0 | 0 |
| nf4_boundary:bfloat16 | 896 | 0 | 0 | 0 | 0 | 0 | 0 |
| special:bfloat16 | 640 | 291 | 0 | 291 | 0 | 0 | 3 |
| b00_values:bfloat16 | 2779 | 136 | 0 | 136 | 0 | 0 | 2 |

## Limitations
- No GPU: MUFU.RCP bit patterns, fp16/bf16 hardware rounding, FTZ behaviour and the SIMT accumulation order are taken from source + SASS + PTX spec and are **pending direct tests** (GT-*).
- The MMA (tensor-core) and cuBLAS paths have hardware/library-defined accumulation order: their contract files keep those fields UNKNOWN; KCQ on those paths is restricted to tolerance-based (non-bit-exact) diagnostics.
- Which libbitsandbytes_cuda*.so is loaded depends on the Kaggle torch CUDA version (recorded by GT-ENV). SASS was checked for sm_75 and sm_120 in all eight CUDA libraries present.
- Spec documents are cited, not fetched.

## Decision
Gate B1: **PASS**. One backend (bnb 0.51.0 NF4/bs64 CUDA, primary SIMT fp16 path) has a complete, source-backed contract; it is EXTRACTED, not VERIFIED — B02 must run gpu_contract_tests.py before any bit-exactness claim.

Timing (s): {'inputs': 0.1, 'sass': 40.0, 'cpu_compare': 6.4, 'tests': 7.6, 'total': 54.6}
