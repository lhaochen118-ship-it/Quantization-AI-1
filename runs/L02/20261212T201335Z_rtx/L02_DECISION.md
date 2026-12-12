# L02 (CDQ) seed-17 chain on Kaggle RTX PRO 6000 — gate L-CDQ-1: BLOCKED (preflight P2)

- Step 1: Z03 harness on Qwen2.5-0.5B-Instruct: G2 PASS (runs/Z03/20261212T201335Z): FP32 wikitext 14.24, GPTQ W3g128 23.88,
  checkpoint sha256 8c206c6c… (the P3 reference for L02).
- Step 2: L02 shard seed 17. P1 and P-fp16 passed on both models, but P2 (teacher eligibility >=30% of relevant pairs in
  >=3/4 families and >=300 eligible held-out pairs) FAILED on the primary (0.5B-Instruct: only family F2 eligible,
  32 held-out pairs) and on the preregistered fallback (1.5B-Instruct). The arms were never run; no outcome statistic exists.
- Per L01-SPEC-1.0 this is BLOCKED (not FAIL): the synthetic pair generator must be revised under a new spec version
  (L01-SPEC-1.1) before CDQ can be tested. The table's other FAIL rows are "not evaluated" consequences of the stop.
- Hardware deviation: spec names T4; run used RTX PRO 6000 (fp16 policy recorded in preflight.json).
- Not done (owner decision): revising the generator is a spec change; it was not attempted autonomously.
