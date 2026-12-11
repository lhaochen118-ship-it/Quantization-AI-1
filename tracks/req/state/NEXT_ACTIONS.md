# REQ next actions (event-driven, no wave barrier)

1. Orchestrator: run `req-r01` (local) -> gate R01; then dispatch `req-r02-o` (GPU, OLMoE, ~0.6 h).
2. On R02_O PASS: gates write `R02_O.quant`; dispatch `req-r03-o-s17/s29/s43` in parallel (GPU, ~1.2 h each) and
   `req-r05-o` (GPU, needs only R02_O.quant to compute; scientifically gated on R03_O+R04_O PASS — hold dispatch
   until then unless the orchestrator explicitly allows pre-computation without gate use).
3. On each R03_O shard DONE: dispatch matching `req-r04-o-s*` (Kaggle CPU, inputs_from the R03 shard, same account).
4. R03_O gate (H1, 3 seeds) + R04_O gate -> R05_O. R05_O gate writes `R05_O.arm_cfg` -> `req-r06-o`.
   R05_O FAIL with capacity -> R18_O trigger (review). R05_O FAIL without capacity -> stop O family candidate.
5. Replace planning est_h with measured R02 timings (`r02_summary.json`: oracle_s_per_1k_tokens, quant_*_s, load).
6. Phase 2 (on request): R07_O (load/quality + ARC/HellaSwag/PIQA/WinoGrande validation), R08_O (seeds 17/29/43),
   R09_O (fold/kernel parity, packed bytes, latency 32 prompts), RG_O evidence, Q family (R02_Q after R06_O+R03N).
