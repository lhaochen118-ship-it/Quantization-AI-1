# A01 gate A1 — PASS

Model Qwen__Qwen2.5-0.5B rev 060db6499f32faf8b98477b0a26969ef7d8b9987, float64, CPU, RMSNorm float64 patch: True.

- TC-A01-01: PASS — all-layer paired gate/up/down hidden permutation exact; unpaired control breaks
- TC-A01-02: PASS — GQA-consistent head permutation and intra-head V-dim permutation exact (all layers)
- TC-A01-03: PASS — invalid GQA mappings (KV-only, cross-group query) break the function
- TC-A01-04: PASS — residual-stream permutation through RMSNorm gamma/tied embedding exact; RoPE intra-head Q/K perm and gamma-less residual perm excluded (break); composition exact; restoration exact
- TC-A01-05: PASS — module graph and parameter shapes unchanged (no runtime op/metadata, identical quantized bytes); group size 128 divides every in_features

| transform | max abs dlogit | after undo |
|---|---|---|
| mlp_valid | 8.527e-14 | 0.0e+00 |
| mlp_unpaired_control | 1.953e+01 | 0.0e+00 |
| head_valid | 5.151e-14 | 0.0e+00 |
| vdim_valid | 4.352e-14 | 0.0e+00 |
| gqa_kv_only_control | 9.595e+00 | 0.0e+00 |
| gqa_cross_group_control | 9.039e+00 | 0.0e+00 |
| rope_qk_intra_head_control | 1.056e+01 | 0.0e+00 |
| residual_valid | 2.300e-13 | 0.0e+00 |
| residual_without_gamma_control | 3.894e+01 | 0.0e+00 |
| composed_valid | 9.326e-14 | 0.0e+00 |

Descriptive: RTN W4 g128 squared weight error, real weights (relative change vs identity)

| layer | down random perm | down colnorm-sorted | q_proj residual colnorm-sorted |
|---|---|---|---|
| 0 | +0.21% | -5.19% | -31.75% |
| 6 | -0.02% | -3.94% | -2.44% |
| 12 | -0.28% | -7.35% | -4.07% |
| 18 | -0.00% | -3.08% | -9.62% |
| 23 | -0.06% | -7.29% | -4.70% |
