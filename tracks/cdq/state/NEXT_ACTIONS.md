# CDQ — Next actions

1. Orchestrator: launch `cdq-e02-m0` (E01 runs locally first). On E02 PASS launch `cdq-e03q-w2/-w3/-w4` in parallel.
   Check `smoke.json → cells.gptq.solver_smoke` (seconds, peak VRAM, acceptance) and revise est_h for E05–E07.
2. On E03_Q PASS: launch `cdq-e05-{pw,ld01,ld03,ld1}` in parallel. `gates.py E05` writes `E05.lambda_D` to
   state/selections.json (only on PASS).
3. With `E05.lambda_D` locked: launch all `cdq-e06-*` (9 shards: 5 gate arms + 4 descriptive CN controls) and
   `cdq-e07-{code,scale,both}` in parallel.
4. Phase 2 (on request): E04_Q/L, E03_L/E04_L (Llama-3.2-3B), E08_Q/L (seeds 17/29/43), E09_Q/L (WikiText-2 PPL +
   ARC/HellaSwag/PIQA/WinoGrande validation, exact bytes), CG_Q/CG_L/CG_ALL evidence aggregation; Wave-2 prep.
5. If E03_Q FAILS on eligibility: revise generator on fit/dev only, bump PREREG threshold_version, rerun E02/E03.
