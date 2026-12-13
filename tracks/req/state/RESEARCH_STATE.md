# REQ research state (clean-room) — 2026-12-11

## What exists (code, not evidence)
- `code/req/oracle.py` exact simplex-QP oracle (FISTA warm start + vectorised active-set, CPU fp64), k=2 segment closed
  form, exhaustive-face reference, N_1 one-swap sets, small-pool exhaustive (top k+2), random-swap controls, KKT residual.
- `code/req/quant.py` W3 g128 RTN and GPTQ-style (column error feedback, batched over experts) reimplementations,
  exact bit packing (numpy reference + fast torch), byte accounting.
- `code/req/moe.py` runtime-inspected MoE adapter (fused 3-D or ModuleList experts; tuple/non-tuple block returns),
  single REQ forward for teacher / quantized student / corrected router; captures, early stop, chunked-vocab NLL/KL,
  own greedy KV-cache loop.
- `code/req/router.py` targets (imitation, OPERA-style masked imitation, reweight, REQ swap, equal-rate placebo,
  margin-bin shuffled labels), matched Delta-W trainer (label KD or direct block-output loss), fold, AUC.
- `code/req/runner.py` nodes R02-R06; `code/req/synth.py` R01; `run.py`, `jobs.py`, `gates.py` per CONTRACT.

## Evidence so far
- R01 (local CPU, synthetic only, NOT LLM evidence): all checks PASS. Supplied toy reproduced exactly (max abs diff
  4e-17 on reweight/exchange gains); exchange increment 3.0% / 6.9% / 19.3% at corr 0 / .5 / .9; general-k QP equals
  exhaustive enumeration (k<=5), KKT < 1e-13; degenerate cases, packing roundtrip, native-gain representation,
  nesting/permutation invariants, GPTQ<=RTN Hessian error all pass. Toy student negative transfer kept on record.
- No GPU/LLM result exists yet. R03N novelty: coordinator reports preliminary narrowed PASS (state/novelty).

## Open risks
- H2 is the decisive high-risk gate (toy student transfer ~0). W3-headroom risk preregistered.
- GPTQ Hessians use teacher-prefix (FP) inputs, not sequentially quantized inputs (documented deviation).
- Projected/Jacobian metric (R04) not run; deferred to R14/R17.

## Phase 2 code (2026-12-11, still no GPU evidence)
- `code/req/phase2.py`: R07 (same-k load on C4 dev + OOD slices, JS vs native, drops; zero-shot ARC-E/C, HellaSwag,
  PIQA, WinoGrande validation via `code/req/tasks.py`), R08 (frozen candidate, seeds 17/29/43: R05 block H2 + R06
  causal H3 in one model load), R09 (folded router + dequantized experts written into the native modules; parity,
  exact k, codes, bytes, latency with kernel limitation), R13 (W2/W4 pilots), R14 (oracle ablations from R03
  traces, CPU), R15 (trace budgets 2k/32k). Gates for all + RG_* evidence summary. PREREG addendum A (no v1
  threshold changed). R12B (external baselines) and R17 (causal mechanism) not yet coded.

## FINAL STATE 2026-12-13 (supersedes "no evidence" statements above)
- PASS: R01, R03N (novelty, narrowed), R02_O (OLMoE adapter/parity; RTN chosen, dev NLL 2.822 vs GPTQ 2.917), R02_Q (Qwen1.5-MoE: hook parity 0.0, block rel err max 4.2e-3, route agreement excl. ties 1.0, FP NLL 2.500, logits rel err REQ-vs-native 0.044, oracle 0.33 s/1k tokens, peak VRAM 78.3 GB; GPTQ chosen).
- FAIL (genuine, audited): R03_O 2.95% [2.87, 3.04] (RTN), R03_Q 3.29% [2.86, 3.80] (GPTQ); threshold ≥ 5%. Invalid GPTQ race run of R03_O = 3.2% (kept in results_superseded as diagnostic).
- H1 failed on both pilots → kill criterion met → REQ stopped before R05. No preregistered rescue applies. Nothing dispatchable.
- Report: `../REPORT_NEGATIVE.md`; audits: `audit_R03_O.md`, `audit_R03_Q.md`; full analysis: repo `HANDOFF_STATUS.md` §8.2.
