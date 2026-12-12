# B02 — Bit-Accurate Emulator vs Native Kernel Parity — gate B2: **PASS**

Run dir: `runs/B02/20261212T204939Z` · job W2-02 · wave 2 · track KCQ · 2026-12-12T20:53:23Z

## Question
Does the B01 emulator reproduce the native bitsandbytes 0.51.0 NF4 CUDA kernels bit-for-bit on the target GPU, is every mismatch explained by a named contract field, and does kernel-exact scoring change a code-candidate ranking compared with fake-quant scoring?

## Environment
```
{
 "cuda_available": true,
 "torch": "2.11.0+cu130",
 "torch_cuda": "13.0",
 "python": "3.13.16 (main, Oct  1 2026, 15:40:24) [GCC 13.3.0]",
 "device": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
 "capability": "sm_120",
 "total_mem_gb": 95.0,
 "sms": 188,
 "driver": "580.178.04",
 "bitsandbytes": {
  "wheel_candidates": [
   "/kaggle/input/datasets/nhtnguyn1234/qv02-assets/wheels/bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl"
  ],
  "wheel": "/kaggle/input/datasets/nhtnguyn1234/qv02-assets/wheels/bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl",
  "wheel_sha256": "9ba3e1fdb5744408447501cdd47f65a348fe32701f4e93dc15e4896bff678fe4",
  "pip_cmd": "/usr/bin/python3 -m pip install --no-index --no-deps --disable-pip-version-check /kaggle/input/datasets/nhtnguyn1234/qv02-assets/wheels/bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl",
  "pip_rc": 0,
  "pip_tail": "Processing /kaggle/input/datasets/nhtnguyn1234/qv02-assets/wheels/bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl\nInstalling collected packages: bitsandbytes\nSuccessfully installed bitsandbytes-0.51.0\n",
  "how": "installed_offline_from_wheel",
  "version": "0.51.0",
  "file": "/usr/local/lib/python3.13/dist-packages/bitsandbytes/__init__.py"
 },
 "native": "bitsandbytes 0.51.0 cuda backend",
 "loaded_libs": {
  "/usr/local/lib/python3.13/dist-packages/bitsandbytes/libbitsandbytes_cuda130.so": "14bc8f6a1475d49eaa1adb0d8dd677100b45f0d4dd30298279d9c334ada5978a"
 },
 "sm_code_in_wheel_B01_static": {
  "libbitsandbytes_cuda130.so": [
   true,
   [
    "sm_100",
    "sm_120",
    "sm_75",
    "sm_80",
    "sm_86",
    "sm_89",
    "sm_90"
   ]
  ]
 },
 "sm_code_runtime_cuobjdump": {
  "libbitsandbytes_cuda130.so": [
   [
    "sm_100",
    "sm_120",
    "sm_75",
    "sm_80",
    "sm_86",
    "sm_89",
    "sm_90"
   ],
   "cuobjdump"
  ]
 },
 "sm120_code_kind": "SASS (cubin for this arch ships in the loaded lib; no PTX JIT needed)",
 "hw_rcp_oracle": "triton 3.6.0 inline_asm rcp.approx.ftz.f32",
 "hw_rcp_error": null
}
```

## Criteria

| id | passed | criterion | measured |
|---|---|---|---|
| ENV | yes | bnb 0.51.0 imported and its CUDA kernels ran on the target GPU; B01 contract + emulator sha256 verified; every explanation pointer resolves in the contract | {"blocked": null, "contracts_ok": true, "invalid_pointers": [], "native": "bitsandbytes 0.51.0 cuda backend", "hw_rcp": "triton 3.6.0 inline_asm rcp.approx.ftz.f32"} |
| TC-B02-01 | yes | random arithmetic parity (quantize codes/packed/absmax, dequantize, SIMT gemm incl. nested) for fp16/bf16/fp32 inputs: zero UNEXPLAINED mismatches | {"compared": 152345764, "by_class": {"EXPLAINED": 14690}, "error": false} |
| TC-B02-02 | yes | rounding-tie parity (threshold ties, literal discriminators, dequant/scale/product/output-cast ties, both signs): zero UNEXPLAINED mismatches | {"compared": 176661, "by_class": {"EXPLAINED": 72}, "error": false} |
| TC-B02-03 | yes | saturation/overflow/non-finite parity: native matches contract (zero UNEXPLAINED; UB only where the contract declares UB) | {"compared": 29784, "by_class": {}, "error": false} |
| TC-B02-04 | yes | packing/tile parity: packed bytes (incl. odd tail), absmax, dequantized values and SIMT outputs around tile boundaries match; out-of-scope shapes within tolerance | {"compared": 401540, "by_class": {}, "error": false} |
| TC-B02-05 | yes | candidate ranking: every native-emulator score bitwise-verified against bnb gemm_4bit and KCQ classified (real discrepancy demonstrated, or parity-only) | {"n_trials": 24, "n_candidates_per_trial": 64, "all_verified_bitwise": true, "n_top1_disagree": 2, "n_real_discrepancy": 1, "mean_kendall_tau_b": 0.9811921296296297, "max_regret_over_spread": 0.03938310007358007, "max_regret_over_best_native_score": 0.0004292949578152052, "control_fq32_top1_disagree |
| B01_GT_SUITE | yes | B01 gpu_contract_tests.py executed on the GPU; every failed GT test is explained (none UNEXPLAINED) | {"suite": {"GT-ENV": {"passed": true, "seconds": 0.02, "error": null}, "GT-Q4": {"passed": true, "seconds": 1.93, "error": null}, "GT-RCP": {"passed": true, "seconds": 0.01, "error": null}, "GT-DQ4": {"passed": true, "seconds": 1.74, "error": null}, "GT-NEST": {"passed": true, "seconds": 0.49, "erro |
| CPU_TESTS | yes | jobs/B02/test_b02.py (harness logic) passes | {"returncode": 0, "tail": ["18 passed in 1.64s"]} |
| ATLAS | yes | no UNEXPLAINED contract mismatch anywhere | {"unexplained": 0, "errors": []} |

## Mismatch atlas summary (per test case; counts of mismatching elements by class)

| tc | compared | EXPLAINED | EXPLAINED_UB | OUT_OF_PRIMARY_SCOPE | UNEXPLAINED |
|---|---|---|---|---|---|
| TC-B02-01 | 152345764 | 14690 | 0 | 0 | 0 |
| TC-B02-02 | 176661 | 72 | 0 | 0 | 0 |
| TC-B02-03 | 29784 | 0 | 0 | 0 | 0 |
| TC-B02-04 | 401540 | 0 | 0 | 0 | 0 |
| TC-B02-05 | 48263424 | 0 | 0 | 0 | 0 |
| B01-GT | 0 | 0 | 0 | 0 | 0 |

Rows by comparison (mismatch rows only; full list in `mismatch_atlas.csv`):

| tc | case | dtype | comparison | quantity | n | mismatches | class | contract fields |
|---|---|---|---|---|---|---|---|---|
| TC-B02-01 | random:896x896:M1:nested0:bias0 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 896 | 486 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:896x896:M1:nested0:bias1 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 896 | 503 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:896x896:M1:nested0:bias0 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 896 | 481 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:896x896:M1:nested0:bias1 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 896 | 493 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:128x896:M1:nested0:bias0 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 128 | 66 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:128x896:M1:nested0:bias1 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 128 | 76 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:128x896:M1:nested0:bias0 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 128 | 65 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:128x896:M1:nested0:bias1 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 128 | 69 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:4864x896:M1:nested0:bias0 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 4864 | 2634 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:4864x896:M1:nested0:bias1 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 4864 | 2638 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:4864x896:M1:nested0:bias0 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 4864 | 2566 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:4864x896:M1:nested0:bias1 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 4864 | 2685 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:896x4864:M1:nested0:bias0 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 896 | 494 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:896x4864:M1:nested0:bias1 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 896 | 478 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:896x4864:M1:nested0:bias0 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 896 | 468 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:896x4864:M1:nested0:bias1 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 896 | 488 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-02 | nf4_threshold_boundary | float32 | native_vs_model_fp64_literals | code(nibble, incl. pad) | 896 | 31 | EXPLAINED | /code_rounding/rule;/scale/computation/expression |
| TC-B02-02 | nf4_threshold_boundary | float32 | native_vs_model_midpoint | code(nibble, incl. pad) | 896 | 28 | EXPLAINED | /code_rounding/rule;/code_rounding/codebook_tie_break;/weight_code/codebook |
| TC-B02-02 | threshold_literal_discriminators | float32 | native_vs_model_fp64_literals | code(nibble, incl. pad) | 64 | 8 | EXPLAINED | /code_rounding/rule;/scale/computation/expression |
| TC-B02-02 | threshold_literal_discriminators | float32 | native_vs_model_midpoint | code(nibble, incl. pad) | 64 | 5 | EXPLAINED | /code_rounding/rule;/code_rounding/codebook_tie_break;/weight_code/codebook |

## TC-B02-05 candidate ranking (fake-quant vs native-emulator, fp16 SIMT decode path)

- trials 24, candidates/trial 64, all native scores bitwise-verified: True
- top-1 disagreements: 2; real discrepancies (prereg): 1; mean Kendall tau_b 0.9812; max regret/spread 0.03938310007358007; max regret/best native score 0.0004292949578152052
- control (fake-quant fp64 vs fp32 matmul) top-1 disagreements: 0
- classification: **RANKING_DISCREPANCY_DEMONSTRATED**

| linear | row | blk | top1 fq | top1 nat | tau_b | reversals | regret/spread | verified | real |
|---|---|---|---|---|---|---|---|---|---|
| layers.0.self_attn.q_proj | 610 | 8 | 61 | 61 | 0.9802 | 20/2016 | 0 | True | False |
| layers.0.self_attn.q_proj | 768 | 12 | 46 | 46 | 0.9960 | 4/2016 | 0 | True | False |
| layers.0.self_attn.q_proj | 491 | 10 | 62 | 62 | 0.9544 | 46/2016 | 0 | True | False |
| layers.0.self_attn.q_proj | 800 | 7 | 60 | 60 | 0.9871 | 13/2016 | 0 | True | False |
| layers.0.mlp.down_proj | 224 | 34 | 16 | 16 | 0.9812 | 19/2016 | 0 | True | False |
| layers.0.mlp.down_proj | 131 | 30 | 26 | 18 | 0.9107 | 90/2016 | 0.03938 | True | True |
| layers.0.mlp.down_proj | 432 | 21 | 53 | 53 | 0.9792 | 21/2016 | 0 | True | False |
| layers.0.mlp.down_proj | 370 | 44 | 8 | 8 | 0.9950 | 5/2016 | 0 | True | False |
| layers.12.self_attn.q_proj | 281 | 3 | 20 | 20 | 0.9573 | 43/2016 | 0 | True | False |
| layers.12.self_attn.q_proj | 708 | 7 | 35 | 35 | 0.9950 | 5/2016 | 0 | True | False |
| layers.12.self_attn.q_proj | 396 | 11 | 16 | 16 | 0.9891 | 11/2016 | 0 | True | False |
| layers.12.self_attn.q_proj | 97 | 13 | 62 | 62 | 0.9881 | 12/2016 | 0 | True | False |
| layers.12.mlp.down_proj | 336 | 7 | 44 | 44 | 0.9911 | 9/2016 | 0 | True | False |
| layers.12.mlp.down_proj | 799 | 24 | 58 | 58 | 0.9940 | 6/2016 | 0 | True | False |
| layers.12.mlp.down_proj | 724 | 64 | 62 | 62 | 0.9792 | 21/2016 | 0 | True | False |
| layers.12.mlp.down_proj | 850 | 37 | 35 | 35 | 0.9732 | 27/2016 | 0 | True | False |
| layers.23.self_attn.q_proj | 487 | 0 | 23 | 23 | 0.9871 | 13/2016 | 0 | True | False |
| layers.23.self_attn.q_proj | 815 | 11 | 14 | 14 | 0.9921 | 8/2016 | 0 | True | False |
| layers.23.self_attn.q_proj | 677 | 6 | 15 | 15 | 0.9792 | 21/2016 | 0 | True | False |
| layers.23.self_attn.q_proj | 83 | 5 | 36 | 36 | 0.9950 | 5/2016 | 0 | True | False |
| layers.23.mlp.down_proj | 479 | 44 | 7 | 7 | 0.9921 | 8/2016 | 0 | True | False |
| layers.23.mlp.down_proj | 175 | 23 | 30 | 30 | 0.9980 | 2/2016 | 0 | True | False |
| layers.23.mlp.down_proj | 323 | 69 | 26 | 27 | 0.9623 | 38/2016 | 0.003615 | True | False |
| layers.23.mlp.down_proj | 284 | 30 | 52 | 52 | 0.9921 | 8/2016 | 0 | True | False |

## Decision
Gate B2: **PASS** — no unexplained contract mismatch remains and a real (preregistered) ranking discrepancy between fake-quant and native-exact scoring was demonstrated and bitwise-verified on the native kernel. KCQ method claim may proceed to B03.

KCQ method-claim status: **CONTINUE (RANKING_DISCREPANCY_DEMONSTRATED)**

Timing (s): {"bnb": 7.3, "cpu_tests": 4.8, "b01_gt_suite": 9.9, "TC-B02-01": 11.2, "TC-B02-02": 0.1, "TC-B02-03": 0.0, "TC-B02-04": 0.4, "TC-B02-05": 188.3, "total": 223.8}

## Method
See jobs/B02/PREREG_B02.md (copied to src/). Raw per-comparison results: native_parity_report.json; per-mismatch classification: mismatch_atlas.csv; B01 GT suite: b01_gpu_contract_tests/.
