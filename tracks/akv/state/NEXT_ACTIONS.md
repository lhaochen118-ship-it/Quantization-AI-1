# AKV next actions

1. Phase-1 chain: K02 → K03_Q (3 shards) → K04_Q (writes `K04_Q.m`) → K05_Q, then K06_Q (mech + shift).
2. After K06_Q PASS: K07_Q (2k and 8k shards) → K09R_Q (3 seeds) and K09T_Q in parallel → `gates.py KG_Q` (NEEDS_REVIEW) → review.
   - K15_Q opens once K04/K05/K06 pass; it has no `needs`.
   - K13_Q opens on K05 + K06 + K08; K14_Q on K03 + K04 + K05; K17_Q on K03 + K04.
3. L family once K06_Q and K08 pass (priority policy): K03_L … K09T_L → KG_L → KG_ALL (pooled cross-family CI computed for review).
4. Replace est_h with measured timings. Watch two things:
   - K07 8k: the per-layer seal loop is about 250 blocks per layer.
   - K09T: per-token decode through the reference backend.
5. Blocked, needs assets staged: Qwen2.5-7B (K10), Llama-3.1-8B (K11), official baseline repos (K12B: KIVI, KVQuant, OptR, Argus), then K16/K20 on the scale models.

## 2026-12-12 after K05_Q FAIL (see audit_K05_Q.md)
- Genuine FAIL, no requeue. Q main claim stopped (rescue consumed).
- Dispatchable: K17_Q (diagnostic). L family (K03_L…) awaits owner/coordinator decision.
- Draft negative report is in the audit reply.

## 2026-12-13 after K03_L PASS and K17_Q PASS
- K03_L PASS (cross-term structure replicates on Llama). K04_L is DAG-ready but held by priority policy; running K04_L/K05_L requires owner decision (frozen candidate akv-v2-regsolver, unchanged thresholds, no rescue).
- K17_Q PASS (diagnostic): cancellation survives projection/GQA.
- Close KG_Q as FAIL (reason K05_Q). Proposed new direction (new PREREG): AKV on top of static-calibrated grid; controls static_calib alone and static_calib + OptR-separate.

## 2026-12-13 after K05_L FAIL (see audit_K05_L.md)
- Genuine FAIL in the L family too. Plan §09 "no improvement across 2 families" is met, so the AKV main claim stops. KG_L and KG_ALL cannot pass.
- Remaining work: optional K17_L diagnostic, then the negative report (draft in audit replies).
