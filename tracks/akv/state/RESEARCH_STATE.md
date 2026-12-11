# AKV research state — 2026-12-11 (phase 1 code ready, no LLM results yet)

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

## Deviations from the plan (all recorded in PREREG)
1. K03–K06 are **layer-local** trace analyses with a head-local (pre-W_O) metric. Cross-layer propagation is measured end-to-end in K07, and post-W_O analysis is deferred to K17.
2. Mechanism traces use T=1024 because few C4 docs are long enough. K02 uses 512/2k as the plan says. 8k is in K07.
3. K05 runs at 2-bit only. The 3/4-bit dev matrix is K13.
4. K05 uses fresh dev docs (skip the first 64), so the m selected in K04 is not evaluated on the docs that selected it.
5. The historical-anchor control is RoPE-misaligned by construction and is labelled that way. The random anchors are Gaussian, moment-matched to the causal probes.
6. The joint STE control gets 32 Adam steps, which is not exactly equal FLOPs; encoder seconds are logged per arm.
7. gates.py prints `NEEDS_REVIEW` for K08/KG_*. This status is not in the `gate_evidence_schema.json` enum.
8. KIVI and RTN are reimplementations, not official code.

## Open risks
- In the tiny random smoke models attention is near-uniform, so smoke gains are meaningless.
- Target transformers version: the code needs `AttentionInterface` (≥4.48). The mask interface is registered if present.
