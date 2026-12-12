# B03 — KCQ Bounded Native-Semantics Code Refinement — gate B3: **FAIL**

Run dir: `runs/B03/20261212T213242Z` · job W3-02 · wave 3 · track KCQ · classification **KCQ_ENGINEERING_PARITY_FINDING** · 2026-12-12T21:43:45Z

## Question
At identical physical bytes, does refining NF4 codes with an objective scored by the bit-exact native inference math (K2) beat the identical refinement scored with fake-quant math (K1) and bnb's own NF4 (K0) on native-kernel quality, or give a real quality/latency Pareto gain?

## Criteria

| id | passed | criterion |
|---|---|---|
| ENV | yes | CUDA GPU + bitsandbytes 0.51.0 CUDA backend + model/data assets present; B02 prerequisite PASS (CONTINUE) recorded |
| TC-B03-01 | yes | matched baselines: every arm's packed bytes == K0, quant_state bit-identical, total physical bytes equal; one H set + one calibration tensor for all arms |
| TC-B03-02 | yes | bounded refinement: proposals == preregistered budget for K1/K2/K1n; exact own objective non-increasing per sweep and final <= K0 per linear; K2 table == native dequant for every (block, code); every final candidate re-scored with the emulator's native objective |
| TC-B03-03 | yes | native execution confirmation (tolerance 0): native dequantize_4bit of every serialized linear == emulator; native SIMT gemm_4bit == emulator on the sample; native-model logits == emulated-weight-model logits |
| TC-B03-04 | yes | model quality measured with the native kernel (ppl/NLL + top-1 accuracy, wikitext-2 + C4) for all arms, paired bootstrap CIs computed |
| TC-B03-05 | yes | deployment measured on the same device: bytes, peak memory, prefill/decode latency, throughput for all arms |
| CPU_TESTS | yes | jobs/B03/test_b03.py passes |
| B3_NATIVE_BENEFIT | NO | QUALITY_GAIN (K2 beats K1 and K0 on native NLL, CI95 excludes 0, both datasets, task metric not significantly worse) OR PARETO_GAIN |

## Native-kernel quality (ppl; top-1 next-token accuracy)

| arm | wikitext-2 ppl | C4 ppl | wikitext-2 acc | C4 acc | bytes |
|---|---|---|---|---|---|
| FP_bf16 | 13.0870 | 20.3752 | 0.48431 | 0.41313 | - |
| K0 | 14.5877 | 22.5858 | 0.46954 | 0.40006 | 457187808 |
| K1 | 14.1799 | 21.7483 | 0.47370 | 0.40501 | 457187808 |
| K2 | 14.1913 | 21.8247 | 0.47351 | 0.40479 | 457187808 |
| K1n | 14.2027 | 21.8094 | 0.47362 | 0.40429 | 457187808 |

## Paired bootstrap over windows (mean per-window difference, 95 % CI)

| comparison | dataset | ΔNLL mean | ΔNLL CI95 | Δacc mean | Δacc CI95 |
|---|---|---|---|---|---|
| K2-K1 (primary) | wikitext2 | +0.000804 | [-0.000426, +0.002037] | -0.000187 | [-0.000940, +0.000576] |
| K2-K1 (primary) | c4 | +0.003509 | [+0.002255, +0.004812] | -0.000225 | [-0.000962, +0.000515] |
| K2-K0 (primary) | wikitext2 | -0.027553 | [-0.030192, -0.024911] | +0.003975 | [+0.003132, +0.004828] |
| K2-K0 (primary) | c4 | -0.034280 | [-0.036653, -0.031820] | +0.004729 | [+0.003774, +0.005687] |
| K1-K0 | wikitext2 | -0.028357 | [-0.030937, -0.025773] | +0.004162 | [+0.003326, +0.005046] |
| K1-K0 | c4 | -0.037789 | [-0.040126, -0.035472] | +0.004954 | [+0.004023, +0.005893] |
| K2-K1n | wikitext2 | -0.000805 | [-0.002256, +0.000582] | -0.000110 | [-0.000857, +0.000646] |
| K2-K1n | c4 | +0.000703 | [-0.000741, +0.002154] | +0.000500 | [-0.000290, +0.001294] |
| K1-K1n | wikitext2 | -0.001609 | [-0.003007, -0.000183] | +0.000077 | [-0.000666, +0.000830] |
| K1-K1n | c4 | -0.002806 | [-0.004091, -0.001540] | +0.000725 | [+0.000000, +0.001466] |
| K1n-K0 | wikitext2 | -0.026748 | [-0.029364, -0.024150] | +0.004085 | [+0.003155, +0.005022] |
| K1n-K0 | c4 | -0.034983 | [-0.037342, -0.032598] | +0.004229 | [+0.003313, +0.005133] |

## Deployment (same device; paired bootstrap over repetitions)

| arm | prefill s (2048 tok) | prefill tok/s | decode ms/tok | decode tok/s | peak MB above resident |
|---|---|---|---|---|---|
| K0 | 0.0511 | 40114 | 12.718 | 78.6 | 597.5 |
| K1 | 0.0510 | 40120 | 12.710 | 78.7 | 597.5 |
| K2 | 0.0511 | 40115 | 12.716 | 78.6 | 597.5 |
| K1n | 0.0511 | 40109 | 12.714 | 78.7 | 597.5 |

| comparison | Δ mean s | CI95 | rel. to ref |
|---|---|---|---|
| K2-K1:prefill | +0.000007 | [-0.000004, +0.000018] | +0.0131% |
| K2-K1:decode | +0.000005 | [-0.000009, +0.000018] | +0.0419% |
| K2-K0:prefill | -0.000001 | [-0.000011, +0.000010] | -0.0014% |
| K2-K0:decode | -0.000002 | [-0.000024, +0.000019] | -0.0152% |
| K1-K0:prefill | -0.000007 | [-0.000018, +0.000003] | -0.0145% |
| K1-K0:decode | -0.000007 | [-0.000027, +0.000012] | -0.0571% |

## Layer proxy (never sufficient for a pass)

Σ native objective / Σ wHw: K0 4.901486e-03, K1 2.053070e-03, K2 2.051854e-03, K1n 2.061650e-03
; codes changed vs K0: K1 62014610, K2 62026676, K1n 61848217
; K2 vs K1 codes differ: 43352822

## Native execution confirmation

```
{
 "dequant": {
  "K0": {
   "linears": 168,
   "bit_mismatch": 0
  },
  "K1": {
   "linears": 168,
   "bit_mismatch": 0
  },
  "K2": {
   "linears": 168,
   "bit_mismatch": 0
  },
  "K1n": {
   "linears": 168,
   "bit_mismatch": 0
  }
 },
 "simt": {
  "cases": 168,
  "outputs": 608256,
  "bit_mismatch": 0,
  "examples": []
 },
 "e2e_logits": {
  "K0": {
   "bitwise_equal": true,
   "max_abs_logit_diff": 0.0
  },
  "K1": {
   "bitwise_equal": true,
   "max_abs_logit_diff": 0.0
  },
  "K2": {
   "bitwise_equal": true,
   "max_abs_logit_diff": 0.0
  }
 },
 "table_bit_mismatch_total": 0,
 "k0_emulator_RN_code_mismatch_total (diagnostic)": 0
}
```

## Decision
Gate B3: **FAIL** — every engineering criterion passed (same bytes, bounded refinement, native kernel == emulator) but the native-scored refinement K2 did not beat both K1 and K0 with CIs excluding 0 and gave no measured Pareto gain: **KCQ remains an engineering parity finding** (no native-benefit method claim).

Classification: **KCQ_ENGINEERING_PARITY_FINDING**

Timing (s): {"cpu_tests": 5.0, "assets": 22.2, "fp_eval": 15.4, "hessians": 12.9, "k0_and_tables": 0.6, "refine": {"K1": 155.8, "K2": 156.4, "K1n": 156.6}, "pack_and_dequant_parity": 0.7, "tc03b_simt": 0.9, "build_and_tc03c": 1.6, "eval": 62.5, "deploy": 49.2, "total": 662.4}

## Method
See jobs/B03/PREREG_B03.md (copied to src/). Raw: b03_results.json, per_window_metrics.csv, layer_objectives.csv, kcq_candidate_manifest.json, native_model_metrics.csv.

## Limitations
- Held-out task metric is top-1 next-token accuracy (no downstream task datasets are staged offline).
- H from the unquantized bf16 model (non-sequential); one model (Qwen2.5-0.5B), one format (NF4 bs64 nested).
- The refinement objective targets the prefill (dequant+cuBLAS) path; the decode SIMT path is verified and timed but not optimized.
