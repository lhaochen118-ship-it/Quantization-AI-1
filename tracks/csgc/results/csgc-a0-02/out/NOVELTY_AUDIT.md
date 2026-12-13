# A0-02 — CSGC-KV novelty audit (gate A-G1), 2026-12-13

- Scope: extends the AKV K08 matrix (`tracks/akv/state/novelty/K08_AUDIT.md`, read-only). That audit read the full
  text of 12 works and the official code of OptR, Argus and Attention Matching.
- New this round: a web search on 2026-12-13 for calibrated-range + correction KV methods, plus re-checks of the
  OptR, Argus, RoLaQ, Dual-QK, KVarN, ODM-KV, ReadKV, MixKVQ and HeadQ pages.
- Limits:
  - For the new 2026 works only the abstract or HTML page was read. No new official code was cloned this round.
  - OpenReview and under-review venues were not searchable.
- This audit is preliminary and is not a certificate of novelty.

## Claim under test (exact combination)
1. A static per-(layer, kv-head) range-calibrated 2-bit KV grid, frozen.
2. Encode time, per cache instance and per block: bounded discrete V-code moves (|dz| <= 1, move budget) on that
   frozen grid.
3. The target is the total attention-output error, including the key-induced term. It comes from strictly causal
   past queries in the full hybrid-cache context with GQA rows.
4. The move is accepted only if a disjoint causal validation LCB is > 0. Otherwise the codes fall back exactly to the
   calibrated codes.
5. Bytes are identical and there is no new decode op.

## Overlap matrix (what each work already covers)
| Work | Static range calibration | Output-aware objective | Key-induced term in V target | Per-instance encode-time discrete code choice | Causal query source | Validation/fallback | Verdict vs claim |
|---|---|---|---|---|---|---|---|
| OptR (2608.02691 v4) | fixed clip ratios 0.96 K / 0.92 V (not searched); rotations calibrated offline | yes, post-W_O | **no** (code-verified in K08: V loss = ‖P̂ΔV W_O‖²) | no (fixed clip→quantize→pack pipeline, rotations frozen) | offline traces | no | covers items 1 and the "separate" control; not 2–4 |
| Argus/CALFA-KV (2611.10511 v2, 5 Dec 2026) | offline joint codebook/centre/radial fit to post-W_O SSE | yes, explicit cross term | at codebook level, offline only | no (nearest codeword at runtime; online anchor-set update = FP16 token retention) | offline calibration | no | covers the objective and the cross term; not 2 or 4 |
| Attention Matching (2602.16284), KVSculpt (2603.27819) | n/a (compaction) | yes | V refit given K (continuous) | continuous, offline | synthetic/self-study or recent queries | no | covers the V-refit idea; not discrete codes on a fixed grid |
| SQuat (2503.24358), QuantWM (2609.26425), MixKVQ (2512.19206), Dual-QK (2610.09827) | — | logit/score level | n/a (K side only) | SQuat: sequential key rounding from prompt queries | prefill/historical queries | no | covers causal query-aware code selection for **keys** |
| AQUA-KV (2501.19392) | — | reconstruction MSE | V predicted from reconstructed K (MSE) | predictor + residual quantization | offline | no | covers K→V conditioning, not the cancellation target |
| KVQuant, KIVI, SKVQ, OSCAR (2605.17757), RoLaQ (2610.20686), WUSH-KV (2609.38121) | **yes**: offline clipping/range calibration (RoLaQ: learnable range with attention-output supervision) | partly | no | no | offline | no | cover item 1 fully: static range calibration is prior art |
| KVLinC (2510.05373), HeadQ (2605.03562, withdrawn) | — | — | key-error compensation via extra state / side codes | read-time correction | — | no | compensation with extra bytes; differs by bytes and op |
| ReadKV (2610.11245), ODM-KV (NeurIPS 2026, abstract only), RDKV (2605.08317) | — | output distortion | — | precision allocation (VR) | read time / first-order | no | different object (bit allocation) |
| KVarN (2606.03458), Local Affine (2612.03029) | calibration-free normalization / local affine | — | — | — | — | — | not overlapping |
| Weight-PTQ analogues: OmniQuant LWC+GPTQ, AdaRound/GPTQ after clip search | yes (weights) | layer output | n/a | offline rounding optimization | calibration set | no | **obviousness risk**: "calibrate range, then optimize rounding" is a standard PTQ recipe |

## Verdict: NARROWED-GO (combination/setting novelty only; HIGH obviousness risk)
No checked work does items 2–4 together on a calibrated KV grid. Specifically:
- none chooses V codes per instance at encode time against the total output error, including the key term, from
  causal past queries;
- none uses disjoint causal validation with exact fallback.

The following are prior art and must NOT be claimed:
- static range calibration (KVQuant/OptR/OSCAR/RoLaQ);
- output-aware or post-W_O objectives and the K/V cross term (OptR/Argus);
- value refit given keys (Attention Matching/KVSculpt);
- causal query-aware code selection in general (SQuat/QuantWM);
- K→V conditioning (AQUA-KV);
- the generic recipe "calibrate the range, then optimize rounding" (weight PTQ).

The defensible contribution, if it exists, is empirical:
- a held-out post-W_O gain beyond the strongest calibrated same-byte control, at identical bytes;
- a causal acceptance/fallback rule that controls false acceptance.

A new title is not a novelty argument.

Gate A-G1:
- The verdict is NARROWED-GO, which the plan admits as "narrowly revised claim approved".
- The coordinator/owner must ratify the narrowed claim before the GPU wave.
- The PREREG is frozen and hash-locked (`prereg_lock.json`). The arms are frozen in PREREG §3.

Residual risks:
- Reviewers may judge the work incremental. Argus authors could publish per-instance encoding.
- ODM-KV and the 2026 works above were checked at abstract level only.
- The audit must be re-run before A3-01 and before any submission.

Sources: https://arxiv.org/abs/2608.02691 , https://arxiv.org/html/2608.02691v4 , https://arxiv.org/abs/2611.10511 ,
https://arxiv.org/abs/2610.20686 , https://arxiv.org/abs/2610.09827 , https://arxiv.org/abs/2606.03458 ,
https://arxiv.org/pdf/2605.17757 , https://arxiv.org/html/2609.38121 , https://arxiv.org/pdf/2609.26425 ,
https://arxiv.org/pdf/2501.19392 , https://arxiv.org/pdf/2510.05373 , https://arxiv.org/pdf/2605.03562 ,
https://arxiv.org/pdf/2610.11245 , https://arxiv.org/html/2512.19206v1 , https://neurips.cc/virtual/2026/poster/153808 ,
https://arxiv.org/pdf/2605.08317 , https://arxiv.org/pdf/2612.03029 , https://arxiv.org/pdf/2608.14191 , plus the K08 list.
