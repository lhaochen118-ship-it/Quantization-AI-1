# A02 gate A2 — FAIL

- PR-1/TC-A02-01..04: FAIL — Under RTN and GPTQ: A4 beats A0, best-of-8 random, A2 (second-moment sort) and A3 (InvarExplore-style), Δ>0, CI low>0, every seed Δ>0
- PR-2: PASS — On top of GPTQ act-order (static groups): A4 beats A0, Δ>0, CI low>0 (kill criterion c)
- PR-3: PASS — Bytes identical across arms (packed size check, first/last layer, q_proj & down_proj)
- PR-4: PASS — Bounded search: A4 wall time <= 900 s per seed
- PR-5/TC-A02-05: PASS — Group-axis ablation: A4's Π_ffn on gate rows (unaffected axis) changes RTN error < 1e-6 rel

| comparison | Δ | 95% CI | per seed |
|---|---|---|---|
| A4_vs_A0_rtn | -0.0072 | [-0.0170, +0.0022] | -0.0080, -0.0085, -0.0053 |
| A4_vs_A1best_rtn | -0.0097 | [-0.0189, -0.0009] | -0.0106, -0.0099, -0.0087 |
| A4_vs_A2_rtn | +0.0102 | [+0.0074, +0.0133] | +0.0107, +0.0083, +0.0117 |
| A4_vs_A3_rtn | -0.0111 | [-0.0208, -0.0016] | -0.0118, -0.0123, -0.0091 |
| A4f_vs_A3_rtn | -0.0004 | [-0.0017, +0.0009] | -0.0010, -0.0004, +0.0000 |
| A2_vs_A0_rtn | -0.0177 | [-0.0280, -0.0072] | -0.0189, -0.0169, -0.0172 |
| A4_vs_A0_gptq | +0.1093 | [+0.0989, +0.1190] | +0.1037, +0.1099, +0.1143 |
| A4_vs_A1best_gptq | +0.0891 | [+0.0793, +0.0982] | +0.0847, +0.0890, +0.0937 |
| A4_vs_A2_gptq | -0.0069 | [-0.0139, -0.0019] | -0.0124, -0.0060, -0.0023 |
| A4_vs_A3_gptq | +0.1093 | [+0.0988, +0.1191] | +0.1037, +0.1104, +0.1138 |
| A4f_vs_A3_gptq | +0.0102 | [+0.0035, +0.0158] | +0.0079, +0.0102, +0.0125 |
| A2_vs_A0_gptq | +0.1154 | [+0.1063, +0.1243] | +0.1147, +0.1152, +0.1163 |
| A4ao_vs_A0ao | +0.0101 | [+0.0043, +0.0156] | +0.0091, +0.0104, +0.0108 |
| A0aog_vs_A0ao_descriptive | -0.0046 | [-0.0163, +0.0065] | -0.0057, -0.0041, -0.0040 |

Descriptive ppl (seed 0): {"fp32": 13.069886259964354, "A0_gptq": 14.321971586904246, "A2_gptq": 14.195585406126842, "A4_gptq": 14.365099048493295}

Search: {"0": {"accepted": {"A3": 321, "A4_res": 27, "A4_ffn": 1819}, "A4_res_J_before_after": [1.204740598691355, 1.19597647514278], "search_seconds": {"A0": 0.0, "A2": 0.0, "A3": 50.33351922035217, "A4": 137.99508690834045, "A4f": 5.586732864379883}}, "1": {"accepted": {"A3": 280, "A4_res": 13, "A4_ffn": 1731}, "A4_res_J_before_after": [1.2037448709916272, 1.1996775455553468], "search_seconds": {"A0": 0.0, "A2": 0.0, "A3": 50.63030195236206, "A4": 138.45158457756042, "A4f": 5.5529139041900635}}, "2": {"accepted": {"A3": 317, "A4_res": 19, "A4_ffn": 1753}, "A4_res_J_before_after": [1.2082078097863993, 1.198710563991999], "search_seconds": {"A0": 0.0, "A2": 0.0, "A3": 50.636213302612305, "A4": 137.96995449066162, "A4f": 5.566043853759766}}}
