# Z03 gate G2 — PASS

Model Qwen__Qwen2.5-0.5B-Instruct rev 7ae557604adf67be50417f59c2c2f167def9a775

- TC-Z03-01: PASS — environment lock + model/tokenizer/data hashes emitted
- TC-Z03-02: PASS — FP32 reference reproducible: max|dlogit|<=0.0001 and identical ppl
- TC-Z03-03: PASS — RTN+GPTQ quantize all linears via intended path; GPTQ W4 ppl < RTN W4 ppl; GPTQ proxy<=RTN on >=95% linears; FP ppl in sanity range; GPTQ W4 wikitext degradation <25%
- TC-Z03-04: PASS — serialized bytes = sum(components)+header; codes bytes = formula; reload dequant bit-equal; logits identical pre/post save

FP32 wikitext ppl 14.2425, c4 21.5515

| config | wikitext ppl | c4 ppl |
|---|---|---|
| rtn_w4g128 | 17.0590 | 25.7935 |
| gptq_w4g128 | 15.7233 | 23.3165 |
| rtn_w3g128 | 66.2920 | 87.2399 |
| gptq_w3g128 | 23.8829 | 32.4569 |

Bytes: {"checkpoint_file_bytes": 185963528, "tensor_bytes": 185903424, "safetensors_header_bytes": 60104, "codes_bytes": 178913280, "scales_bytes": 5591040, "zeros_bytes": 1397760, "shape_metadata_bytes": 1344, "unquantized_params_fp16_bytes": 272412416, "unquantized_param_count": 136206208, "padding_bytes": 0, "residual_bytes": 0, "checkpoint_sha256": "e06cb8fce2aa6760cd34d9e885df1bbc84866dcb2293a8222899f509030d075b", "reload_bit_equal_linears": 168, "reload_max_abs_logit_diff": 0.0}
