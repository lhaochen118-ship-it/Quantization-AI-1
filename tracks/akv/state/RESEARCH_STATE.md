# AKV research state — 2026-12-11 (phase 1 released, 07748071d287; phase 2 + wave-2 prep code ready; no LLM results yet)

## Evidence so far
- **K01 (A01), local CPU: all checks pass.** The fp64 identities hold at ~1e-15. Single-pass seal-mask attention matches the per-token incremental cache in fp64 to 7e-16. Codes of sealed blocks are bit-identical when future Q/K/V are perturbed. The audit detects the oracle (future-probe) policy. The port of `toy_reference.py` reproduces the handoff `toy_results.json` exactly (max |Δ| = 0), including the toy headline: correlated, 2-bit, held-out coupled vs separate = 20.3%. This is a CPU toy, **not LLM evidence**.
- **K08: PASS, preliminary and narrowed** (coordinator audit, `state/novelty/K08_AUDIT.md`). The decisive controls are the OptR-style "separate" V target and Argus-style static joint calibration. Both are implemented in K05/K06.
- K02–K06: code complete and smoke-tested on tiny random Qwen2/Llama. No GPU runs yet.

## Implementation map (`code/akv/`)
- `quant.py`: grids (K per-channel per 32-token block, V per-token G=32, RTN per-token), exact bit packing, byte accounting.
- `attn.py`: seal-mask attention with fp32 softmax. This is the exact one-pass simulation of the streaming cache.
- `model_io.py`: HF `AttentionInterface` "akv" with four modes (ref/trace/sim/inc). The true incremental `StreamCache` holds packed codes, fp16 metadata and the FP residual; it drops originals at seal. Also: chunked logits, greedy generation, tiny test models.
- `stream.py`: causal streaming codec on traces, batched over (layer, kv-head). Arms: rtn, separate, origkey, coupled, shuffled, joint-STE, ridge, ridgepolish; plus a static clip control. Probe policies: causal, oracle, random, historical. Also evaluation and the exact decomposition.
- `solver.py`: exact vectorized coordinate descent (columns in parallel, tokens in sequence), ridge on CPU fp64, spectrum.
- `nodes.py`: K02–K06 runners (one model load per shard, traces captured once per doc and reused by every arm). `k01.py`: the A01 checks plus the toy port.

## Phase 2 (code ready, smoke-tested, not run on GPU)
- **K07 incremental AKV codec.** `StreamCache` now refines V codes at seal time. Each block is encoded right after query e_b+R, and chunks are split at seal events so the order is exactly causal. The code reuses `stream.seal_block`, the same arithmetic as the trace simulation. One-pass `sim` mode runs `simulate` per layer inside the real model, so errors propagate across layers. Probe policy `stride` keeps only queries on the lattice e_b+k·R/m: about m queries per layer instead of the whole window, an 8× smaller probe state at m=16, R=128. The probe state is charged in the bytes. Incremental vs simulation parity is about 1e-6 (tests).
- **K09R:** per-seed mechanism-holdout replication plus seeded retrieval. **K09T:** runtime of the reference backend. **KG_ALL:** pooled cross-family primary CI for review.
- **Wave-2 prep:** K13 (bitwidth matrix), K14 (factorial: separate/origkey/λ/sweeps-1 move budget/shuffled/ridge-polish/joint), K15 (m × R × probe policy), K17 (post-W_O projected error, cross-head cancellation, GQA within-group cross). K10/K11 (Qwen 7B / Llama 8B), K12B (official KIVI/KVQuant/OptR/Argus code), K16 and K20 need assets that are not staged. They are not in jobs.py and are BLOCKED.

## Deviations from the plan (all recorded in PREREG)
1. K03–K06 are **layer-local** trace analyses with a head-local (pre-W_O) metric. Cross-layer propagation is measured end-to-end in K07, and post-W_O analysis is deferred to K17.
2. Mechanism traces use T=1024 because few C4 docs are long enough. K02 uses 512/2k as the plan says. 8k is in K07.
3. K05 runs at 2-bit only. The 3/4-bit dev matrix is K13.
4. K05 uses fresh dev docs (skip the first 64), so the m selected in K04 is not evaluated on the docs that selected it.
5. The historical-anchor control is RoPE-misaligned by construction and is labelled that way. The random anchors are Gaussian, moment-matched to the causal probes.
6. The joint STE control gets 32 Adam steps, which is not exactly equal FLOPs; encoder seconds are logged per arm.
7. gates.py prints `NEEDS_REVIEW` for K08/KG_*. This status is not in the `gate_evidence_schema.json` enum.
8. KIVI and RTN are reimplementations, not official code.
9. K07 and later use stride probes, while K05/K06 used linspace probes: the probe sets differ slightly. K15 compares both.
10. K07 "generic dev macro" means next-token top-1 averaged over WikiText-2 val and C4 dev, since short multiple-choice tasks never reach a sealed block at R=128. Retrieval is scored as teacher-forced exact match (equal to greedy exact match).
11. K09T measures the reference PyTorch implementation, not a fused kernel. It supports no deployment-speed claim (that is K20).

## Open risks
- In the tiny random smoke models attention is near-uniform, so smoke gains are meaningless.
- Target transformers version: the code needs `AttentionInterface` (≥4.48). The mask interface is registered if present.

## FINAL STATE 2026-12-13 (supersedes "no LLM results yet" above)
- PASS: K01, K02 (simc parity), K08, K03_Q (neg-cross head-doc fraction b2 .36/.37, b3 .48/.47, b4 .48/.48), K04_Q (single §09 rescue akv-v2-regsolver; λ* m8 .1, m16 .1, m32 .01; oracle gap .30/.32/.33), K03_L (Llama-3.2-3B: identity 2.1e-8; neg-cross fraction b2 .38/.38, b3 .47/.47, b4 .49/.49 — structure replicates on 2nd family), K17_Q (diagnostic: cancellation survives output projection/GQA — projected nmse coupled .0569 vs rtn .0647 vs separate .0636; projected cross coupled −.0179 vs rtn +.0008; within-GQA-group cross −.0162; cancel ratio ≈ .94 for all arms).
- FAIL (genuine, audited): K04_Q v1 (λ=0 overfit: −54/−32/−15% vs RTN), K05_Q (static_calib nmse .0482 beats coupled .0553: −14.8% [−15.7, −14.0]; coupled vs RTN +12.4%, vs separate +9.7% < .10, vs shuffled +8.6%, vs joint STE +13.5%).
- Inference: AKV gains via negative K–V cross term while increasing V error; static per-(layer, head) range calibration halves V error at same bytes → grid choice dominates code shaping at 2-bit.
- Q main claim stopped. L chain K04_L → K05_L would use the frozen candidate, no new rescue; prior expectation: same static_calib problem. Needs owner decision.
- Report: `../REPORT_NEGATIVE.md`; audits: `audit_K04_Q.md`, `audit_K05_Q.md`; full analysis: repo `HANDOFF_STATUS.md` §8.4.
- 2026-12-13: K04_L PASS (m=32, λ=0.01, +8.2%), K05_L FAIL (static_calib beats coupled −17.1%; coupled vs RTN +7.4%, vs separate +4.5%). A05 failed in both families → AKV main claim withdrawn (plan §09). Audit: `audit_K05_L.md`.
