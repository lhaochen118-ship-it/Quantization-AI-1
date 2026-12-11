# AKV next actions

1. Launch K02 (akv-k02-m0), since K01 passed locally. Once A02 passes, launch the three K03_Q shards (b2/b3/b4) in parallel.
2. K03_Q PASS → K04_Q (akv-k04-q-b2). Its gate writes `K04_Q.m` to selections.json.
3. K04_Q PASS → K05_Q (akv-k05-q-b2), then K06_Q (mech + shift shards, in parallel).
4. Replace est_h with the measured `QTRI_PROGRESS` and timing values after the first GPU shard.
5. Phase 2, waiting for the coordinator: K07_Q (incremental AKV codec: prefill/decode with seal-time refinement inside StreamCache, 2k/8k retrieval on synthetic KV plus WikiText-2 dev PPL, packed parity, leak checks), K09R_Q (seeds 17/29/43), K09T_Q (runtime), KG_Q evidence; then the L family; then Wave-2 code prep (K12B, K13, K14, K15, K17).
6. Policy: K03_L is held until K06_Q and K08 (PRIORITY_WAVE1), even though its jobs are listed.
