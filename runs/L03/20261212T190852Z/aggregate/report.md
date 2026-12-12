# L03 — AKV causal K/V interaction test (gate L-AKV-1) — BLOCKED

## BLOCKED

- P1 failed on 48 sequences (max |dlogit| 0.09837 > 0.01)

Status if unblocked: None

## Criteria

- (not evaluated: incomplete)

### stopping_rule_2k

```
{
 "strongest_control_2k": "C1",
 "control_means_2k": {
  "C1": 0.14190920100857815,
  "C2": 0.16443317259351412,
  "C3": 0.16642478170494238
 },
 "R": 0.10672274762431733,
 "ci95": [
  0.051335014241329385,
  0.1551395019101657
 ],
 "n_clusters": 48,
 "n_resamples": 10000,
 "seed": 12345,
 "stop_fail": false
}
```

### complete

```
{
 "2k_seed17": true,
 "8k_seed17": false,
 "seeds_29_43_subset": false
}
```

### P1

```
{
 "n": 48,
 "max_abs_logit_diff": 0.09837055206298828,
 "max_abs_vs_model_own_cache": 0.0,
 "all_passed": false
}
```

### causality_audit

```
{
 "causal_block_checks": 8640,
 "violations": 0,
 "oracle_blocks_non_causal_by_design": 2880
}
```

### P_fp16_policies

```
[
 "none"
]
```

## Reported, not gated (TC-L03-03/05; oracle O is NON-CAUSAL)

```
{
 "C1": {
  "kl_in": 0.14190920100857815,
  "kl_shift": 0.22613592880467573,
  "attn_relmse_in": 0.09013378637610003,
  "attn_relmse_shift": 0.07892000879413293,
  "nll_in": 2.585415634016196,
  "nll_shift": 3.4369312773148217,
  "layer_out_relmse_in": 0.03760980773025343,
  "layer_out_relmse_shift": 0.045699514316766,
  "nll_ref_in": 2.443587340414524,
  "nll_ref_shift": 3.1696325540542603,
  "shift_degradation_kl": 1.5935254881112764
 },
 "C2": {
  "kl_in": 0.16443317259351412,
  "kl_shift": 0.25927342862511676,
  "attn_relmse_in": 0.10454381010256636,
  "attn_relmse_shift": 0.09273844696175122,
  "nll_in": 2.6002024735013642,
  "nll_shift": 3.459902668992678,
  "layer_out_relmse_in": 0.04527282633282286,
  "layer_out_relmse_shift": 0.054739048868719296,
  "anchor_rel_err_rtn": 0.014484495254035007,
  "anchor_rel_err_final": 0.004936751798562808,
  "nll_ref_in": 2.443587340414524,
  "nll_ref_shift": 3.1696325540542603,
  "shift_degradation_kl": 1.5767708214573701
 },
 "C3": {
  "kl_in": 0.16642478170494238,
  "kl_shift": 0.22510361019521952,
  "attn_relmse_in": 0.10569264392951382,
  "attn_relmse_shift": 0.09240435511866156,
  "nll_in": 2.6057949463526406,
  "nll_shift": 3.4056217024723687,
  "layer_out_relmse_in": 0.044968141664159904,
  "layer_out_relmse_shift": 0.05346640736903888,
  "anchor_rel_err_rtn": 0.015957915105415547,
  "anchor_rel_err_final": 0.0014886642893041351,
  "nll_ref_in": 2.443587340414524,
  "nll_ref_shift": 3.1696325540542603,
  "shift_degradation_kl": 1.3525846805333952
 },
 "M": {
  "kl_in": 0.12676426116377115,
  "kl_shift": 0.16396445222198963,
  "attn_relmse_in": 0.09168206047019745,
  "attn_relmse_shift": 0.07623547397583429,
  "nll_in": 2.5765750259160995,
  "nll_shift": 3.360171919067701,
  "layer_out_relmse_in": 0.03679466714745811,
  "layer_out_relmse_shift": 0.03838059499291072,
  "anchor_rel_err_rtn": 0.014278942731935884,
  "anchor_rel_err_final": 0.006769842809707269,
  "nll_ref_in": 2.443587340414524,
  "nll_ref_shift": 3.1696325540542603,
  "shift_degradation_kl": 1.293459613275056
 },
 "O": {
  "kl_in": 0.10117461998015642,
  "kl_shift": 0.1462634519363443,
  "attn_relmse_in": 0.07516469372361219,
  "attn_relmse_shift": 0.07033165926724096,
  "nll_in": 2.5525361225008965,
  "nll_shift": 3.3327885220448175,
  "layer_out_relmse_in": 0.031345821862285246,
  "layer_out_relmse_shift": 0.03530057897245974,
  "anchor_rel_err_rtn": 0.014741168595901398,
  "anchor_rel_err_final": 0.009276260771841608,
  "nll_ref_in": 2.443587340414524,
  "nll_ref_shift": 3.1696325540542603,
  "shift_degradation_kl": 1.445653583527482
 },
 "oracle_gap_NON_CAUSAL": {
  "kl_in_O": 0.10117461998015642,
  "kl_in_M": 0.12676426116377115,
  "R_O_vs_M": 0.20186794723281343,
  "label": "NON-CAUSAL diagnostic; never deployable; excluded from the gate"
 }
}
```

## Systems (measured; reference code, unoptimised)

```
{
 "2048:C1": {
  "encode_s_per_seq_mean": 0.0033333333333333335,
  "peak_workspace_bytes_max": 2798125568
 },
 "2048:C2": {
  "encode_s_per_seq_mean": 0.19854166666666664,
  "peak_workspace_bytes_max": 2798387712
 },
 "2048:C3": {
  "encode_s_per_seq_mean": 2.423125,
  "peak_workspace_bytes_max": 2798125568
 },
 "2048:M": {
  "encode_s_per_seq_mean": 0.13749999999999998,
  "peak_workspace_bytes_max": 2798387712
 },
 "2048:O": {
  "encode_s_per_seq_mean": 0.88875,
  "peak_workspace_bytes_max": 3067845120
 }
}
```

## Physical bytes (P2 dumps)

```
{
 "shard_ctx2048_seed17_C1-C2-C3-M-O_0of1:C1": {
  "cluster": "2048_000",
  "tensor_bytes": 5996544,
  "file_bytes": 6011536,
  "container_header_bytes": 14992,
  "formula_bytes": 5996544,
  "components_dump": {
   "k_codes": 1474560,
   "k_scale": 368640,
   "k_min": 368640,
   "v_codes": 1474560,
   "v_scale": 368640,
   "v_min": 368640,
   "res_k": 786432,
   "res_v": 786432
  },
  "dump_sha256": "c4621128b4794c019cfa3826d63ca60ca0ba99cbd74871dc781b5566ccfb63ae",
  "reload_dequant_bit_exact": true,
  "passed": true
 },
 "shard_ctx2048_seed17_C1-C2-C3-M-O_0of1:C2": {
  "cluster": "2048_000",
  "tensor_bytes": 5996544,
  "file_bytes": 6011536,
  "container_header_bytes": 14992,
  "formula_bytes": 5996544,
  "components_dump": {
   "k_codes": 1474560,
   "k_scale": 368640,
   "k_min": 368640,
   "v_codes": 1474560,
   "v_scale": 368640,
   "v_min": 368640,
   "res_k": 786432,
   "res_v": 786432
  },
  "dump_sha256": "7ed0caa40175666c9886db658b7a0d34357190cef0d321231d761f4389713f0a",
  "reload_dequant_bit_exact": true,
  "passed": true
 },
 "shard_ctx2048_seed17_C1-C2-C3-M-O_0of1:C3": {
  "cluster": "2048_000",
  "tensor_bytes": 5996544,
  "file_bytes": 6011536,
  "container_header_bytes": 14992,
  "formula_bytes": 5996544,
  "components_dump": {
   "k_codes": 1474560,
   "k_scale": 368640,
   "k_min": 368640,
   "v_codes": 1474560,
   "v_scale": 368640,
   "v_min": 368640,
   "res_k": 786432,
   "res_v": 786432
  },
  "dump_sha256": "ee6ae42ae3b916f429aff26e4c5f0eabfa149f2f4275af7eddde0926daca40c1",
  "reload_dequant_bit_exact": true,
  "passed": true
 },
 "shard_ctx2048_seed17_C1-C2-C3-M-O_0of1:M": {
  "cluster": "2048_000",
  "tensor_bytes": 5996544,
  "file_bytes": 6011536,
  "container_header_bytes": 14992,
  "formula_bytes": 5996544,
  "components_dump": {
   "k_codes": 1474560,
   "k_scale": 368640,
   "k_min": 368640,
   "v_codes": 1474560,
   "v_scale": 368640,
   "v_min": 368640,
   "res_k": 786432,
   "res_v": 786432
  },
  "dump_sha256": "1f2014912e4d95d9700bacd0bc001578627b26572bd886600667199c7efbd367",
  "reload_dequant_bit_exact": true,
  "passed": true
 },
 "shard_ctx2048_seed17_C1-C2-C3-M-O_0of1:O": {
  "cluster": "2048_000",
  "tensor_bytes": 5996544,
  "file_bytes": 6011536,
  "container_header_bytes": 14992,
  "formula_bytes": 5996544,
  "components_dump": {
   "k_codes": 1474560,
   "k_scale": 368640,
   "k_min": 368640,
   "v_codes": 1474560,
   "v_scale": 368640,
   "v_min": 368640,
   "res_k": 786432,
   "res_v": 786432
  },
  "dump_sha256": "970d7341ad1db51ed539dad41deba038dc181ba72953476ceae13da70d520db7",
  "reload_dequant_bit_exact": true,
  "passed": true
 }
}
```
