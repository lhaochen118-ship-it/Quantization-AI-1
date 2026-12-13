# FQGQ — next actions (2026-12-13)
1. Coordinator: review B-G0 narrowed verdict and B-G2 FAIL evidence (state/evidence/B1-01.json, results/fqgq-b1-01/out/report.md).
2. Do NOT dispatch fqgq-b2-01 (pruned; also hard-gated by selections["B-G2.pass"] and a refusing fqgq/llm.py). GPU budget: 0 h.
3. Any continuation is a NEW hypothesis requiring owner approval, new candidate id, new PREREG and fresh seeds, e.g.
   a direction-specific (along-δ) curvature estimate instead of a worst-direction L, or "Kron-G + CD" as a YAQA
   variant — the latter is prior art territory (YAQA) and would need its own novelty audit.
4. If B is ever resumed for Wave 2: validate GPTQ against official IST-DASLab gptq.py fasterquant (SPEC §4) and implement
   fqgq/llm.py against PREREG §B2-01 using fqgq/bs_fallback.py (sha256 24a3b69d…ea71f) for all batched GPU passes.
5. Literature follow-ups before any write-up: YAQA/RSAVQ official code status; WarpQuant paper; FAMPWQ venue; Kohli et al. PMLR 328.

## 2026-12-13 ~08:26Z — coordinator: B-G2 FAIL → B2…B5 pruned (NOT_APPLICABLE), 0 GPU-h. Audit: audit_B1_01.md. Restart only with owner-approved new hypothesis + new PREREG + fresh seeds.
