# B03 — KCQ Bounded Native-Semantics Code Refinement — gate B3: **BLOCKED** (SMOKE — NON-EVIDENCE)

Run dir: `runs/B03_SMOKE/20261212T211148Z` · job W3-02 · wave 3 · track KCQ · classification **SMOKE_NON_EVIDENCE** · 2026-12-12T21:13:08Z

> **SMOKE RUN — NOT EVIDENCE.** CPU only; 'native' is the bitsandbytes CPU backend (not the CUDA kernel) or the emulator itself; tiny sizes, possibly synthetic model/data. Do not cite.

## Question
At identical physical bytes, does refining NF4 codes with an objective scored by the bit-exact native inference math (K2) beat the identical refinement scored with fake-quant math (K1) and bnb's own NF4 (K0) on native-kernel quality, or give a real quality/latency Pareto gain?

## Criteria

| id | passed | criterion |
|---|---|---|
| ENV | NO | CUDA GPU + bitsandbytes 0.51.0 CUDA backend + model/data assets present; B02 prerequisite PASS (CONTINUE) recorded |
| TC-B03-01 | yes | matched baselines: every arm's packed bytes == K0, quant_state bit-identical, total physical bytes equal; one H set + one calibration tensor for all arms |
| TC-B03-02 | yes | bounded refinement: proposals == preregistered budget for K1/K2/K1n; exact own objective non-increasing per sweep and final <= K0 per linear; K2 table == native dequant for every (block, code); every final candidate re-scored with the emulator's native objective |
| TC-B03-03 | NO | native execution confirmation (tolerance 0): native dequantize_4bit of every serialized linear == emulator; native SIMT gemm_4bit == emulator on the sample; native-model logits == emulated-weight-model logits |
| TC-B03-04 | yes | model quality measured with the native kernel (ppl/NLL + top-1 accuracy, wikitext-2 + C4) for all arms, paired bootstrap CIs computed |
| TC-B03-05 | NO | deployment measured on the same device: bytes, peak memory, prefill/decode latency, throughput for all arms |
| CPU_TESTS | yes | jobs/B03/test_b03.py passes |
| B3_NATIVE_BENEFIT | yes | QUALITY_GAIN (K2 beats K1 and K0 on native NLL, CI95 excludes 0, both datasets, task metric not significantly worse) OR PARETO_GAIN |

## Native-kernel quality (ppl; top-1 next-token accuracy)

| arm | wikitext-2 ppl | C4 ppl | wikitext-2 acc | C4 acc | bytes |
|---|---|---|---|---|---|
| FP_bf16 | 1382245.8277 | 1383900.9538 | 0.00000 | 0.00000 | - |
| K0 | 1421616.5883 | 1406111.5913 | 0.00000 | 0.00000 | 457187808 |
| K1 | 1355658.7350 | 1373404.7149 | 0.00000 | 0.00000 | 457187808 |
| K2 | 1359313.8672 | 1361020.8217 | 0.00000 | 0.00000 | 457187808 |
| K1n | 1351477.7136 | 1359668.4593 | 0.00000 | 0.00000 | 457187808 |

## Paired bootstrap over windows (mean per-window difference, 95 % CI)

| comparison | dataset | ΔNLL mean | ΔNLL CI95 | Δacc mean | Δacc CI95 |
|---|---|---|---|---|---|
| K2-K1 (primary) | wikitext2 | +0.002693 | [-0.014457, +0.016636] | +0.000000 | [+0.000000, +0.000000] |
| K2-K1 (primary) | c4 | -0.009058 | [-0.040107, +0.012990] | +0.000000 | [+0.000000, +0.000000] |
| K2-K0 (primary) | wikitext2 | -0.044815 | [-0.070000, -0.019713] | +0.000000 | [+0.000000, +0.000000] |
| K2-K0 (primary) | c4 | -0.032593 | [-0.069099, +0.003713] | +0.000000 | [+0.000000, +0.000000] |
| K1-K0 | wikitext2 | -0.047507 | [-0.071877, -0.021159] | +0.000000 | [+0.000000, +0.000000] |
| K1-K0 | c4 | -0.023535 | [-0.051895, +0.000219] | +0.000000 | [+0.000000, +0.000000] |
| K2-K1n | wikitext2 | +0.005781 | [-0.006118, +0.020745] | +0.000000 | [+0.000000, +0.000000] |
| K2-K1n | c4 | +0.000994 | [-0.025318, +0.027306] | +0.000000 | [+0.000000, +0.000000] |
| K1-K1n | wikitext2 | +0.003089 | [-0.019018, +0.025196] | +0.000000 | [+0.000000, +0.000000] |
| K1-K1n | c4 | +0.010052 | [-0.011783, +0.027045] | +0.000000 | [+0.000000, +0.000000] |
| K1n-K0 | wikitext2 | -0.050596 | [-0.072704, -0.028558] | +0.000000 | [+0.000000, +0.000000] |
| K1n-K0 | c4 | -0.033587 | [-0.065369, -0.000897] | +0.000000 | [+0.000000, +0.000000] |

## Deployment (same device; paired bootstrap over repetitions)

| arm | prefill s (2048 tok) | prefill tok/s | decode ms/tok | decode tok/s | peak MB above resident |
|---|---|---|---|---|---|
| K0 | 0.1841 | 695 | 101.343 | 9.9 | - |
| K1 | 0.1930 | 663 | 97.103 | 10.3 | - |
| K2 | 0.1768 | 724 | 98.106 | 10.2 | - |
| K1n | 0.1804 | 709 | 95.457 | 10.5 | - |

| comparison | Δ mean s | CI95 | rel. to ref |
|---|---|---|---|
| K2-K1:prefill | -0.016236 | [-0.027606, -0.003468] | -8.4115% |
| K2-K1:decode | +0.001004 | [+0.000941, +0.001066] | +1.0335% |
| K2-K0:prefill | -0.007331 | [-0.020752, +0.000049] | -3.9818% |
| K2-K0:decode | -0.003237 | [-0.005556, -0.000918] | -3.1940% |
| K1-K0:prefill | +0.008905 | [+0.003516, +0.016344] | +4.8364% |
| K1-K0:decode | -0.004240 | [-0.006623, -0.001858] | -4.1842% |

## Layer proxy (never sufficient for a pass)

Σ native objective / Σ wHw: K0 4.223863e-03, K1 1.333939e-03, K2 1.332476e-03, K1n 1.343594e-03
; codes changed vs K0: K1 3394393, K2 3397307, K1n 3386261
; K2 vs K1 codes differ: 2194034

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
  "cases": 56,
  "outputs": 202752,
  "bit_mismatch": 104774,
  "examples": [
   "0.self_attn.q_proj:K0:M1:135",
   "0.self_attn.q_proj:K0:M3:439",
   "0.self_attn.q_proj:K1:M1:138",
   "0.self_attn.q_proj:K1:M3:445",
   "0.self_attn.q_proj:K2:M1:142",
   "0.self_attn.q_proj:K2:M3:444",
   "0.self_attn.q_proj:K1n:M1:147",
   "0.self_attn.q_proj:K1n:M3:469",
   "0.self_attn.k_proj:K0:M1:17",
   "0.self_attn.k_proj:K0:M3:50"
  ]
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
SMOKE RUN — NON-EVIDENCE. CPU harness check only; no statement about KCQ.

Classification: **SMOKE_NON_EVIDENCE**

Timing (s): {"cpu_tests": 3.0, "assets": 2.2, "fp_eval": 1.4, "hessians": 0.9, "k0_and_tables": 19.7, "refine": {"K1": 3.6, "K2": 3.5, "K1n": 3.4}, "pack_and_dequant_parity": 6.4, "tc03b_simt": 3.2, "build_and_tc03c": 7.1, "eval": 6.8, "deploy": 11.4, "total": 79.6}

## Method
See jobs/B03/PREREG_B03.md (copied to src/). Raw: b03_results.json, per_window_metrics.csv, layer_objectives.csv, kcq_candidate_manifest.json, native_model_metrics.csv.

## Limitations
- Held-out task metric is top-1 next-token accuracy (no downstream task datasets are staged offline).
- H from the unquantized bf16 model (non-sequential); one model (Qwen2.5-0.5B), one format (NF4 bs64 nested).
- The refinement objective targets the prefill (dequant+cuBLAS) path; the decode SIMT path is verified and timed but not optimized.
