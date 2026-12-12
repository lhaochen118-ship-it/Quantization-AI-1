# Audit E08_Q / E08_L FAIL (2026-12-12) — audit only, no PREREG/threshold change, no second pivot

## Config/measurement checks (all OK)
- Node definition (PREREG v1.1 §E08): selected solver + λD vs SAME solver at λD=0, seeds 17/29/43, split = mech holdout.
  Shards match: solver=scale (E07.solver), λD=10 (E05.lambda_D), objective v13 inherited (diff=sq, relevant, primary=True);
  pointwise arm λD=0 same solver. Split = mech (gate JSON "split": "mech"); dev/test not used for decision.
- Same code (code_sha e6ef03166ed0-99c7a92b9a56 for all 6 E08 shards and E05-v2) => same generator v2 / PREREG v1.3.
- Per seed: identical init codes for both arms (e.g. s17 74404fb9…, s29 5fa31156…), equal grad_evals (896) -> budget parity.
- Gate logic matches PREREG: every-seed DNR(cdq)<DNR(pw) AND retention(cdq)≥retention(pw) AND pooled cluster-bootstrap
  ΔDNR CI hi < 0. n_worlds = n_edges (one primary relevant edge per world) -> clustering correct, not a bug.
- Seed-17 Qwen reuse of E05 runs correctly NOT applied (selected solver = scale, rule applies only for code solver).
- Note (not a bug): λD=10 was selected on dev with the code solver (E05-v2); E08 applies it with the scale solver, as
  PREREG prescribes ("selected solver + λD").

## Result: genuine FAIL
- E08_Q mech: pooled DNR pw .235 vs cdq .233, ΔDNR −.0026 [−.0094, +.0038]; seed 29 reversed (.198 → .254).
  Retention +2.64 pp [+2.09, +3.23].
- E08_L mech: pooled ΔDNR +.0026 [−.0002, +.0055]; s17 reversed (.175 → .193). Retention +0.74 pp [+0.45, +1.04].
- Relative DNR reduction: Q 1.1 %, L −1.4 % (target ≥ 10 %).

## What follows (PREREG/DAG)
- E08 FAIL blocks CG_Q, CG_L, CG_ALL (CG_family requires all prerequisites PASS + E08 pooled targets). E09 may still be
  run as a descriptive cost check but cannot rescue CG. The E05 pivot is spent; v1.3 stop rule: no further objective,
  λ or edge-set changes -> the CDQ method claim (DNR reduction) ends; track proceeds as path E (discovery-only atlas).
- Remaining dispatchable: none needed for the method; diagnostic nodes already PASSed (E03_L, E04, E12, E14, E15).
- Reportable: (1) negative: differential δ²-objective does not reduce DNR on mech holdout at matched bytes/budget,
  2 families, 3 seeds; (2) positive secondary: robust pair-sign retention gain (Q +2.6 pp, L +0.7 pp, CI>0) and
  correct-pair gain (Q +11.7 pp) — not a preregistered primary claim; (3) atlas findings from E03/E04/E12/E14/E15.
