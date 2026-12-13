# Next actions (Branch A, CSGC-KV)

1. Coordinator/owner: ratify the NARROWED-GO claim (A0-02). Until then, do not launch A2-01.
2. Coordinator: register the csgc track in ops/qtri.py TRACKS and the job graph (nodes A0_01, A0_02, A1_01 -> A2_01).
3. After ratification, launch csgc-a2-01-q05 (node A2_01): gpu, Qwen2.5-0.5B, 2-bit KV, T=1024, 8 docs/split, assets qtri-asset-data + qtri-asset-qwen-small, est 0.5-1.0 GPU h. It fails cleanly if the asset C4 shard or tokenizer does not reproduce frozen_splits.json. It uses bs_fallback (sha 24a3b69d...) with a bs=1 parity check.
4. Gate A-G3 = gates.py A2_01 (thresholds csgc-prereg-v1, frozen).
5. A3+ requires a PREREG addendum with fresh docs that are disjoint from AKV and from the frozen CSGC splits.

## 2026-12-13 ~07:40Z — Owner ratification
- Owner ratified the NARROWED-GO claim from A-G1 (novelty audit, obviousness risk HIGH acknowledged) and approved A2-01.
- A2_01 removed from QTRI_HOLD in ops/start_qtri.sh; csgc code released via `qtri.py release CSGC` before dispatch.
- PREREG csgc-v1 stays frozen; no threshold changes after any outcome.
