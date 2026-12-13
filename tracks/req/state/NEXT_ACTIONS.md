# REQ next actions (event-driven, no wave barrier)

1. Running per DAG: R01 -> R02_O -> R03_O (3 seeds) -> R04_O (CPU, inputs_from R03) -> R05_O -> R06_O.
2. R06_O DONE: dispatch `req-r07-o` and `req-r09-o` (inputs_from req-r06-o, same account), gate R06 writes
   `R06_O.best_baseline` -> `req-r08-o-s17/s29/s43` after R07_O. RG_O = NEEDS_REVIEW summary of R03/R05-R09 + R03N.
3. Wave 2 coded: R14_<F> (CPU, after R03+R04), R13_<F> (W2/W4, after R05+R06+R03N), R15_<F> (after R05+R06).
   Not coded: R12B/R12 (strong external baselines), R17 (causal mechanism), R10/R11 scale, R16, R20+.
4. Q family uses identical code paths (jobs req-r0X-q*); R02_Q waits for R06_O + R03N per priority policy.
5. Replace planning est_h with R02 measurements; check R07 task-eval wall time on first real run.

## 2026-12-13 FINAL
- REQ stopped (H1 FAIL both families). Do NOT dispatch R04+ / wave 2. Close RG_O, RG_Q as FAIL (reason: R03 H1 FAIL).
- Optional (owner approval, non-gating): descriptive R04_O on existing traces (CPU ~0.2 h) to characterise the null.
- Any continuation = new PREREG + fresh data (e.g. route-drift repair benchmark; W2/W4 never tested).
