# Z03 gate G2 — PASS

Model Qwen__Qwen2.5-0.5B rev 060db6499f32faf8b98477b0a26969ef7d8b9987

- TC-Z03-01: PASS — environment lock + model/tokenizer/data hashes emitted
- TC-Z03-02: PASS — FP32 reference reproducible: max|dlogit|<=0.0001 and identical ppl
- TC-Z03-03: PASS — RTN+GPTQ quantize all linears via intended path; GPTQ W4 ppl < RTN W4 ppl; GPTQ proxy<=RTN on >=95% linears; FP ppl in sanity range; GPTQ W4 wikitext degradation <25%
- TC-Z03-04: PASS — serialized bytes = sum(components)+header; codes bytes = formula; reload dequant bit-equal; logits identical pre/post save

FP32 wikitext ppl 13.0699, c4 20.3535

| config | wikitext ppl | c4 ppl |
|---|---|---|
| rtn_w4g128 | 15.5430 | 24.2468 |
| gptq_w4g128 | 14.2670 | 22.0064 |
| rtn_w3g128 | 51.6165 | 70.5101 |
| gptq_w3g128 | 21.7751 | 30.5504 |

Bytes: {"checkpoint_file_bytes": 185963528, "tensor_bytes": 185903424, "safetensors_header_bytes": 60104, "codes_bytes": 178913280, "scales_bytes": 5591040, "zeros_bytes": 1397760, "shape_metadata_bytes": 1344, "unquantized_params_fp16_bytes": 272412416, "unquantized_param_count": 136206208, "padding_bytes": 0, "residual_bytes": 0, "checkpoint_sha256": "48b4cfb32eba56b1aa51488a8902435d3d52a0dac763a2890df880a671ca1478", "reload_bit_equal_linears": 168, "reload_max_abs_logit_diff": 0.0}
