# L02 gate L-CDQ-1 — BLOCKED

no shard passed preflight: P2 failed on primary and fallback model (generator revision needed -> new spec version).

| id | passed | criterion |
|---|---|---|
| P1 | FAIL | single-token labels; no world/template/node id shared across splits |
| P2 | FAIL | teacher eligibility >=30% of relevant pairs in >=3/4 families and >=300 eligible held-out relevant pairs |
| P-fp16 | FAIL | all hidden states finite on 32 fixed sequences (teacher, fixed policy for all arms) and A0 finite |
| P3 | FAIL | A0 reproduces Z03 GPTQ W3 bytes (checkpoint sha256) and outputs (FP32 wikitext-2 test ppl) |
| V-consistent | FAIL | all shards: same model, dataset hash, GPTQ init codes, fp16 policy, config, eligible set |
| V-budget | FAIL | forward/backward pass counts match across refined arms within +-1% (per seed) |
| V-complete | FAIL | A0 and A1-A4 x seeds 17/29/43 all present and complete |

## Key numbers



