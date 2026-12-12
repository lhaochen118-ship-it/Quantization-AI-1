# B02 — Bit-Accurate Emulator vs Native Kernel Parity — gate B2: **BLOCKED** (SMOKE — NON-EVIDENCE)

Run dir: `runs/B02_SMOKE/20261212T182102Z` · job W2-02 · wave 2 · track KCQ · 2026-12-12T18:21:39Z

> **SMOKE RUN — NOT EVIDENCE.** CPU only; 'native' is the bitsandbytes CPU backend (a different implementation from the CUDA kernel the contract describes) or the emulator itself. Mismatches here say nothing about the CUDA contract.

## Question
Does the B01 emulator reproduce the native bitsandbytes 0.51.0 NF4 CUDA kernels bit-for-bit on the target GPU, is every mismatch explained by a named contract field, and does kernel-exact scoring change a code-candidate ranking compared with fake-quant scoring?

## Environment
```
{
 "cuda_available": false,
 "torch": "2.15.0+cu132",
 "torch_cuda": "13.2",
 "python": "3.13.18 (main, Oct 26 2026, 14:08:19) [Clang 23.1.3 ]",
 "bitsandbytes": {
  "wheel_candidates": [
   "/tmp/claude-0/s/451481194147/scratchpad/b01/whl/bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl"
  ],
  "wheel": "/tmp/claude-0/s/451481194147/scratchpad/b01/whl/bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl",
  "wheel_sha256": "9ba3e1fdb5744408447501cdd47f65a348fe32701f4e93dc15e4896bff678fe4",
  "pip_cmd": "/usr/local/bin/python -m pip install --no-index --no-deps --disable-pip-version-check /tmp/claude-0/s/451481194147/scratchpad/b01/whl/bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl --target /tmp/b02_bnb_tn6byfka",
  "pip_rc": 0,
  "pip_tail": "Processing /tmp/claude-0/s/451481194147/scratchpad/b01/whl/bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl\nInstalling collected packages: bitsandbytes\nSuccessfully installed bitsandbytes-0.51.0\nWARNING: Running pip as the 'root' user can result in broken permissions and conflicting behaviour with the system package manager. It is recommended to use a virtual environment instead: https://pip.pypa.io/warnings/venv\n",
  "how": "installed_offline_from_wheel",
  "version": "0.51.0",
  "file": "/tmp/b02_bnb_tn6byfka/bitsandbytes/__init__.py"
 },
 "native": "bitsandbytes 0.51.0 cpu backend"
}
```

## Criteria

| id | passed | criterion | measured |
|---|---|---|---|
| ENV | NO | bnb 0.51.0 imported and its CUDA kernels ran on the target GPU; B01 contract + emulator sha256 verified; every explanation pointer resolves in the contract | {"blocked": null, "contracts_ok": true, "invalid_pointers": [], "native": "bitsandbytes 0.51.0 cpu backend", "hw_rcp": null} |
| TC-B02-01 | NO | random arithmetic parity (quantize codes/packed/absmax, dequantize, SIMT gemm incl. nested) for fp16/bf16/fp32 inputs: zero UNEXPLAINED mismatches | {"compared": 540036, "by_class": {"EXPLAINED": 253, "EXPLAINED_UB": 435, "UNEXPLAINED": 1141}, "error": false} |
| TC-B02-02 | NO | rounding-tie parity (threshold ties, literal discriminators, dequant/scale/product/output-cast ties, both signs): zero UNEXPLAINED mismatches | {"compared": 59187, "by_class": {"EXPLAINED": 62, "UNEXPLAINED": 81}, "error": false} |
| TC-B02-03 | NO | saturation/overflow/non-finite parity: native matches contract (zero UNEXPLAINED; UB only where the contract declares UB) | {"compared": 20952, "by_class": {"EXPLAINED_UB": 1288, "EXPLAINED": 1856, "UNEXPLAINED": 1271}, "error": false} |
| TC-B02-04 | NO | packing/tile parity: packed bytes (incl. odd tail), absmax, dequantized values and SIMT outputs around tile boundaries match; out-of-scope shapes within tolerance | {"compared": 11809, "by_class": {"UNEXPLAINED": 132, "OUT_OF_PRIMARY_SCOPE": 624}, "error": false} |
| TC-B02-05 | NO | candidate ranking: every native-emulator score bitwise-verified against bnb gemm_4bit and KCQ classified (real discrepancy demonstrated, or parity-only) | {"n_trials": 2, "n_candidates_per_trial": 16, "all_verified_bitwise": false, "n_top1_disagree": 0, "n_real_discrepancy": 0, "mean_kendall_tau_b": 0.9333333333333333, "max_regret_over_spread": 0.0, "max_regret_over_best_native_score": 0, "control_fq32_top1_disagree": 0, "classification": "PARITY_ONLY |
| B01_GT_SUITE | NO | B01 gpu_contract_tests.py executed on the GPU; every failed GT test is explained (none UNEXPLAINED) | {"suite": {}, "failures": {}} |
| CPU_TESTS | yes | jobs/B02/test_b02.py (harness logic) passes | {"returncode": 0, "tail": ["18 passed in 2.84s"]} |
| ATLAS | NO | no UNEXPLAINED contract mismatch anywhere | {"unexplained": 4567, "errors": []} |

## Mismatch atlas summary (per test case; counts of mismatching elements by class)

| tc | compared | EXPLAINED | EXPLAINED_UB | OUT_OF_PRIMARY_SCOPE | UNEXPLAINED |
|---|---|---|---|---|---|
| TC-B02-01 | 540036 | 253 | 435 | 0 | 1141 |
| TC-B02-02 | 59187 | 62 | 0 | 0 | 81 |
| TC-B02-03 | 20952 | 1856 | 1288 | 0 | 1271 |
| TC-B02-04 | 11809 | 0 | 0 | 624 | 132 |
| TC-B02-05 | 1622272 | 0 | 0 | 0 | 1942 |
| B01-GT | 0 | 0 | 0 | 0 | 0 |

Rows by comparison (mismatch rows only; full list in `mismatch_atlas.csv`):

| tc | case | dtype | comparison | quantity | n | mismatches | class | contract fields |
|---|---|---|---|---|---|---|---|---|
| TC-B02-01 | random_mixture | float16 | native_vs_emulator_RN | code(nibble, incl. pad) | 65570 | 64 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-01 | gt_set:b00_values | float16 | native_vs_emulator_RN | code(nibble, incl. pad) | 2780 | 165 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-01 | gt_set:b00_values | float16 | native_vs_emulator_RN | absmax(fp32 bits) | 44 | 2 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-01 | random_mixture | bfloat16 | native_vs_emulator_RN | code(nibble, incl. pad) | 65570 | 64 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-01 | gt_set:b00_values | bfloat16 | native_vs_emulator_RN | code(nibble, incl. pad) | 2780 | 136 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-01 | gt_set:b00_values | bfloat16 | native_vs_emulator_RN | absmax(fp32 bits) | 44 | 2 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-01 | random_mixture | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 65570 | 64 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-01 | gt_set:b00_values | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 2780 | 128 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-01 | gt_set:b00_values | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 2780 | 8 | UNEXPLAINED |  |
| TC-B02-01 | gt_set:b00_values | float32 | native_vs_emulator_RN | absmax(fp32 bits) | 44 | 2 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-01 | random:128x896:M1:nested0:bias0 | float16 | native_vs_emulator | output(float16 bits) | 128 | 74 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested0:bias0 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 128 | 41 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested0:bias0 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 128 | 10 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:128x896:M1:nested0:bias1 | float16 | native_vs_emulator | output(float16 bits) | 128 | 67 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested0:bias1 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 128 | 33 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested0:bias1 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 128 | 11 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:128x896:M1:nested1:bias0 | float16 | native_vs_emulator | output(float16 bits) | 128 | 68 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested1:bias1 | float16 | native_vs_emulator | output(float16 bits) | 128 | 80 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested0:bias0 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 128 | 73 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested0:bias0 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 128 | 40 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested0:bias0 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 128 | 10 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:128x896:M1:nested0:bias1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 128 | 73 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested0:bias1 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 128 | 8 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:128x896:M1:nested0:bias1 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 128 | 39 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested1:bias0 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 128 | 79 | UNEXPLAINED |  |
| TC-B02-01 | random:128x896:M1:nested1:bias1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 128 | 76 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested0:bias0 | float16 | native_vs_emulator | output(float16 bits) | 64 | 35 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested0:bias0 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 64 | 25 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested0:bias0 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 64 | 9 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:64x1088:M1:nested0:bias1 | float16 | native_vs_emulator | output(float16 bits) | 64 | 36 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested0:bias1 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 64 | 18 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested0:bias1 | float16 | native_vs_model_fakequant_fp32 | output(float16 bits) | 64 | 7 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:64x1088:M1:nested1:bias0 | float16 | native_vs_emulator | output(float16 bits) | 64 | 35 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested1:bias1 | float16 | native_vs_emulator | output(float16 bits) | 64 | 38 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested0:bias0 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 64 | 37 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested0:bias0 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 64 | 5 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:64x1088:M1:nested0:bias0 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 64 | 24 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested0:bias1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 64 | 43 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested0:bias1 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 64 | 19 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested0:bias1 | bfloat16 | native_vs_model_fakequant_fp32 | output(bfloat16 bits) | 64 | 1 | EXPLAINED | /dequant/operation_order;/accumulation/product_dtype;/accumulation/reduction_order |
| TC-B02-01 | random:64x1088:M1:nested1:bias0 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 64 | 41 | UNEXPLAINED |  |
| TC-B02-01 | random:64x1088:M1:nested1:bias1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 64 | 39 | UNEXPLAINED |  |
| TC-B02-02 | nf4_threshold_boundary | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 896 | 30 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-02 | nf4_threshold_boundary | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 896 | 1 | UNEXPLAINED |  |
| TC-B02-02 | nf4_threshold_boundary | float32 | native_vs_model_midpoint | code(nibble, incl. pad) | 896 | 21 | EXPLAINED | /code_rounding/rule;/code_rounding/codebook_tie_break;/weight_code/codebook |
| TC-B02-02 | nf4_threshold_boundary | float32 | native_vs_model_midpoint | code(nibble, incl. pad) | 896 | 24 | UNEXPLAINED |  |
| TC-B02-02 | threshold_literal_discriminators | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 64 | 8 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-02 | threshold_literal_discriminators | float32 | native_vs_model_midpoint | code(nibble, incl. pad) | 64 | 3 | EXPLAINED | /code_rounding/rule;/code_rounding/codebook_tie_break;/weight_code/codebook |
| TC-B02-02 | threshold_literal_discriminators | float32 | native_vs_model_midpoint | code(nibble, incl. pad) | 64 | 6 | UNEXPLAINED |  |
| TC-B02-02 | simt_weight_lut_product_tie | float16 | native_vs_emulator | output(float16 bits) | 22 | 11 | UNEXPLAINED |  |
| TC-B02-02 | simt_weight_lut_product_near_tie | float16 | native_vs_emulator | output(float16 bits) | 26 | 15 | UNEXPLAINED |  |
| TC-B02-02 | simt_weight_lut_product_tie | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 20 | 8 | UNEXPLAINED |  |
| TC-B02-02 | simt_weight_lut_product_near_tie | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 26 | 16 | UNEXPLAINED |  |
| TC-B02-03 | special_values | float16 | native_vs_emulator_RN | code(nibble, incl. pad) | 640 | 99 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | special_values | float16 | native_vs_emulator_RN | code(nibble, incl. pad) | 640 | 128 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-03 | special_values | float16 | native_vs_emulator_RN | absmax(fp32 bits) | 10 | 2 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | extreme_scale | float16 | native_vs_emulator_RN | code(nibble, incl. pad) | 768 | 215 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | extreme_scale | float16 | native_vs_emulator_RN | code(nibble, incl. pad) | 768 | 192 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-03 | saturation_pm_absmax | float16 | native_vs_emulator_RN | code(nibble, incl. pad) | 1536 | 640 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | saturation_pm_absmax | float16 | native_vs_emulator_RN | code(nibble, incl. pad) | 1536 | 384 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-03 | special_values | bfloat16 | native_vs_emulator_RN | code(nibble, incl. pad) | 640 | 99 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | special_values | bfloat16 | native_vs_emulator_RN | code(nibble, incl. pad) | 640 | 192 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-03 | special_values | bfloat16 | native_vs_emulator_RN | absmax(fp32 bits) | 10 | 2 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | special_values | bfloat16 | native_vs_emulator_RN | absmax(fp32 bits) | 10 | 1 | UNEXPLAINED |  |
| TC-B02-03 | extreme_scale | bfloat16 | native_vs_emulator_RN | code(nibble, incl. pad) | 768 | 1 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | extreme_scale | bfloat16 | native_vs_emulator_RN | code(nibble, incl. pad) | 768 | 128 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-03 | extreme_scale | bfloat16 | native_vs_emulator_RN | code(nibble, incl. pad) | 768 | 180 | UNEXPLAINED |  |
| TC-B02-03 | extreme_scale | bfloat16 | native_vs_emulator_RN | absmax(fp32 bits) | 12 | 1 | UNEXPLAINED |  |
| TC-B02-03 | saturation_pm_absmax | bfloat16 | native_vs_emulator_RN | code(nibble, incl. pad) | 1536 | 128 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | saturation_pm_absmax | bfloat16 | native_vs_emulator_RN | code(nibble, incl. pad) | 1536 | 256 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-03 | saturation_pm_absmax | bfloat16 | native_vs_emulator_RN | code(nibble, incl. pad) | 1536 | 256 | UNEXPLAINED |  |
| TC-B02-03 | saturation_pm_absmax | bfloat16 | native_vs_emulator_RN | absmax(fp32 bits) | 24 | 2 | UNEXPLAINED |  |
| TC-B02-03 | special_values | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 640 | 99 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | special_values | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 640 | 192 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-03 | special_values | float32 | native_vs_emulator_RN | absmax(fp32 bits) | 10 | 2 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | special_values | float32 | native_vs_emulator_RN | absmax(fp32 bits) | 10 | 1 | UNEXPLAINED |  |
| TC-B02-03 | extreme_scale | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 768 | 128 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-03 | extreme_scale | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 768 | 250 | UNEXPLAINED |  |
| TC-B02-03 | extreme_scale | float32 | native_vs_emulator_RN | absmax(fp32 bits) | 12 | 2 | UNEXPLAINED |  |
| TC-B02-03 | extreme_scale | float32 | native_vs_emulator | value(float32 bits) | 768 | 53 | UNEXPLAINED |  |
| TC-B02-03 | saturation_pm_absmax | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 1536 | 256 | EXPLAINED | /code_rounding/quotient_computation;/scale/computation/expression |
| TC-B02-03 | saturation_pm_absmax | float32 | native_vs_emulator_RN | code(nibble, incl. pad) | 1536 | 384 | UNEXPLAINED |  |
| TC-B02-03 | saturation_pm_absmax | float32 | native_vs_emulator_RN | absmax(fp32 bits) | 24 | 4 | UNEXPLAINED |  |
| TC-B02-03 | dequant_extreme_absmax | float32 | native_vs_emulator | value(float32 bits) | 1024 | 136 | UNEXPLAINED |  |
| TC-B02-03 | simt_extremes | float16 | native_vs_emulator | output(float16 bits) | 15 | 1 | EXPLAINED_UB | /nonfinite_policy/nan_weight;/nonfinite_policy/inf_weight |
| TC-B02-03 | simt_extremes | float16 | native_vs_emulator | output(float16 bits) | 15 | 1 | UNEXPLAINED |  |
| TC-B02-04 | N1:K64:M3 | float16 | native_vs_emulator | output(float16 bits) | 3 | 1 | UNEXPLAINED |  |
| TC-B02-04 | N1:K1024:M3 | float16 | native_vs_emulator | output(float16 bits) | 3 | 2 | UNEXPLAINED |  |
| TC-B02-04 | N1:K1088:M3 | float16 | native_vs_emulator | output(float16 bits) | 3 | 2 | UNEXPLAINED |  |
| TC-B02-04 | N4:K64:M1 | float16 | native_vs_emulator | output(float16 bits) | 4 | 3 | UNEXPLAINED |  |
| TC-B02-04 | N4:K64:M3 | float16 | native_vs_emulator | output(float16 bits) | 12 | 11 | UNEXPLAINED |  |
| TC-B02-04 | N4:K1024:M1 | float16 | native_vs_emulator | output(float16 bits) | 4 | 3 | UNEXPLAINED |  |
| TC-B02-04 | N4:K1024:M3 | float16 | native_vs_emulator | output(float16 bits) | 12 | 8 | UNEXPLAINED |  |
| TC-B02-04 | N4:K1088:M1 | float16 | native_vs_emulator | output(float16 bits) | 4 | 3 | UNEXPLAINED |  |
| TC-B02-04 | N4:K1088:M3 | float16 | native_vs_emulator | output(float16 bits) | 12 | 7 | UNEXPLAINED |  |
| TC-B02-04 | N5:K64:M1 | float16 | native_vs_emulator | output(float16 bits) | 5 | 4 | UNEXPLAINED |  |
| TC-B02-04 | N5:K64:M3 | float16 | native_vs_emulator | output(float16 bits) | 15 | 6 | UNEXPLAINED |  |
| TC-B02-04 | N5:K1024:M1 | float16 | native_vs_emulator | output(float16 bits) | 5 | 2 | UNEXPLAINED |  |
| TC-B02-04 | N5:K1024:M3 | float16 | native_vs_emulator | output(float16 bits) | 15 | 7 | UNEXPLAINED |  |
| TC-B02-04 | N5:K1088:M1 | float16 | native_vs_emulator | output(float16 bits) | 5 | 3 | UNEXPLAINED |  |
| TC-B02-04 | N5:K1088:M3 | float16 | native_vs_emulator | output(float16 bits) | 15 | 8 | UNEXPLAINED |  |
| TC-B02-04 | above_tile_m:N129:K1088:M4 | float16 | native_vs_SIMT_emulator+tolerance | output(float16) | 516 | 320 | OUT_OF_PRIMARY_SCOPE | /accumulation/reduction_order;/tiling/shape_constraints |
| TC-B02-04 | N1:K64:M3 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 3 | 2 | UNEXPLAINED |  |
| TC-B02-04 | N1:K1024:M3 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 3 | 2 | UNEXPLAINED |  |
| TC-B02-04 | N1:K1088:M1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 1 | 1 | UNEXPLAINED |  |
| TC-B02-04 | N1:K1088:M3 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 3 | 2 | UNEXPLAINED |  |
| TC-B02-04 | N4:K64:M1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 4 | 2 | UNEXPLAINED |  |
| TC-B02-04 | N4:K64:M3 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 12 | 6 | UNEXPLAINED |  |
| TC-B02-04 | N4:K1024:M1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 4 | 2 | UNEXPLAINED |  |
| TC-B02-04 | N4:K1024:M3 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 12 | 7 | UNEXPLAINED |  |
| TC-B02-04 | N4:K1088:M1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 4 | 2 | UNEXPLAINED |  |
| TC-B02-04 | N4:K1088:M3 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 12 | 6 | UNEXPLAINED |  |
| TC-B02-04 | N5:K64:M1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 5 | 2 | UNEXPLAINED |  |
| TC-B02-04 | N5:K64:M3 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 15 | 6 | UNEXPLAINED |  |
| TC-B02-04 | N5:K1024:M1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 5 | 4 | UNEXPLAINED |  |
| TC-B02-04 | N5:K1024:M3 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 15 | 7 | UNEXPLAINED |  |
| TC-B02-04 | N5:K1088:M1 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 5 | 3 | UNEXPLAINED |  |
| TC-B02-04 | N5:K1088:M3 | bfloat16 | native_vs_emulator | output(bfloat16 bits) | 15 | 8 | UNEXPLAINED |  |
| TC-B02-04 | above_tile_m:N129:K1088:M4 | bfloat16 | native_vs_SIMT_emulator+tolerance | output(bfloat16) | 516 | 304 | OUT_OF_PRIMARY_SCOPE | /accumulation/reduction_order;/tiling/shape_constraints |
| TC-B02-05 | layers.0.self_attn.q_proj:row610:blk1 | float16 | native_vs_emulator(candidates) | output(float16 bits) | 2048 | 706 | UNEXPLAINED |  |
| TC-B02-05 | layers.0.self_attn.q_proj:row768:blk2 | float16 | native_vs_emulator(candidates) | output(float16 bits) | 2048 | 1236 | UNEXPLAINED |  |

## TC-B02-05 candidate ranking (fake-quant vs native-emulator, fp16 SIMT decode path)

- trials 2, candidates/trial 16, all native scores bitwise-verified: False
- top-1 disagreements: 0; real discrepancies (prereg): 0; mean Kendall tau_b 0.9333; max regret/spread 0.0; max regret/best native score 0
- control (fake-quant fp64 vs fp32 matmul) top-1 disagreements: 0
- classification: **PARITY_ONLY_ENGINEERING**

| linear | row | blk | top1 fq | top1 nat | tau_b | reversals | regret/spread | verified | real |
|---|---|---|---|---|---|---|---|---|---|
| layers.0.self_attn.q_proj | 610 | 1 | 0 | 0 | 0.8667 | 8/120 | 0 | False | False |
| layers.0.self_attn.q_proj | 768 | 2 | 9 | 9 | 1.0000 | 0/120 | 0 | False | False |

## Decision
SMOKE RUN — NON-EVIDENCE. Harness exercised on CPU; no statement about the CUDA contract. (criteria evaluated for harness checking only; unexplained here = 4567)

KCQ method-claim status: **N/A (smoke)**

Timing (s): {"bnb": 2.8, "cpu_tests": 3.6, "TC-B02-01": 12.6, "TC-B02-02": 1.8, "TC-B02-03": 0.4, "TC-B02-04": 2.1, "TC-B02-05": 14.2, "total": 37.6}

## Method
See jobs/B02/PREREG_B02.md (copied to src/). Raw per-comparison results: native_parity_report.json; per-mismatch classification: mismatch_atlas.csv; B01 GT suite: b01_gpu_contract_tests/.
