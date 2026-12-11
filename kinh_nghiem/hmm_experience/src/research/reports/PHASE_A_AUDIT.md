# PHASE A — Repository & registry audit (30/11/2026)

*Deliverable 1 of Phase A (Master Execution Plan v1.0 §III-A; plan v1.1 §2). Every number below comes from the registry,
the code or a command run on 30/11; run IDs are given where a run produced the number.*

## 1. State checked

| Item | Value | How |
|---|---|---|
| Branch / HEAD at audit start | `hmm-core-localization` @ 6887d09 (then merge ae5d276) | git |
| Registry | 509 runs: 491 ok, 17 superseded, 1 invalid; 0 duplicate run_ids | `research/registry/runs.jsonl` |
| Rows without git commit | 195 `nogit` (all with `remote_kernel` + `remote_run_id`) | registry |
| Non-finite metrics | exactly 4 runs, all `ORACLE_motion.NLL` on nordseg1-tw (A24) | registry scan |
| Cells with > 1 ok row | E18: 98 / 131 ; all experiments: 119 / 307 | `research/audit/current_view.py` |
| Cells where "last ok row in file" ≠ "newest code version" | **0** (no table used a wrong run) | same |
| Correctness gate G0 | PASS 4/4 (after installing scipy / scikit-learn, A40) | `tests/test_hmm_core.py` |
| Scheduler tests | PASS | `research/sched/test_sched.py` |
| Selector tests (new) | PASS 6/6 (incl. IMM stay=0 == fixed mixture) | `tests/test_selector.py` |

## 2. Architecture map (code → experiment → registry → finding)

| Module | Experiments (registry `experiment_id`) | Findings |
|---|---|---|
| `hmmloc/hmm.py` (forward, lag smoother, kernels, velocity models) | all | — |
| `hmmloc/emission.py`, `infoaware.py`, `motion.py` | E01, E15, E18 | F02, F11, F13 |
| `hmmloc/select.py` (new: cross-fit, one-SE, R@1 guard, stacking, stability) | E38 | (W1) |
| `hmmloc/exp/bench.py` (+ block statistics A45, integrity counters A42, broad mode) | every experiment since 30/11 | — |
| `hmmloc/exp/e07_motionev.py` | E18 (main table v1) | F08, F15–F18, F27 |
| `hmmloc/exp/e38_selector.py` (new) | E38 (selector v2 + exact v1 replica) | (W1) |
| `hmmloc/exp/e21_offline.py` | E37 | F28 |
| `hmmloc/exp/e18_geofusion.py` → `e44_geoprop.py` (new) | E34 → E44–E46 | F22 → F33 |
| `hmmloc/exp/e42_rho.py`, `e43_oracle.py` (new) | E42, E43 | F31, F32 |
| `research/sched/` (plan, orchestrate, costs, sources, accounts) | waves W0, W1 | — |
| `kaggle/l4x4/` (multi-GPU runner) | k09, k11, W2 | F21, F22, F33 |

## 3. Inconsistencies found and their status

| ID | Finding | Status |
|---|---|---|
| A24 | NaN ORACLE rows: `chain_kernel` before 3c497f9 normalised all-zero rows across the nordseg block gap | **resolved** (F29); filters now count guard events |
| A37 | implicit current view | **checked, no impact**; tool kept |
| A38 | 2–5 test sequences on 7 datasets; Nordland blocks not spatially independent | rule + block statistics (A45) in place; recount in `PHASE_A_STATISTICAL_AUDIT.md` |
| A39 | registry schema lacks config/code identity | new runs carry `git_commit`, `code_sha` (build-pinned), `config_hash`, `integrity` |
| A40 / A47 | fresh cloud container: missing scipy; shallow clone | `requirements.txt`; `git fetch --unshallow` documented |
| A41 / A46 | selection optimism; v1 grids at their edge for LV/LV+ME | fixed in PROTOCOL v2 (E38) |
| A42 | silent reset guard | counted; 0 events / 0 non-finite inputs on every cell checked so far |
| A43 | E34 single+geo used HMM-found candidates | fixed (fair arms, F33) |
| A44 | SeqSLAM NLL from an uncalibrated softmax(5·s) | `seqslam_cal` baseline in E38 |
| A45 | no per-block data → statistics not recomputable | `blockstats.npz` in every new run |
| A48 | cross-platform reproduction is not bit-identical (float32 BLAS) | criterion: identical R@1/selections, metrics within 1e-6 relative |
| Docs | F04 numbers are pre-A25/A26 runs; handoff P5 has the current ones | noted; numbers kept for history |

## 4. Provenance of the 195 `nogit` rows (A36 / A2-d)

With the full history (A47) every `nogit` row has a merge commit (upper bound of its build time). The decisive evidence is
re-execution: wave W1 re-runs the v1 pipeline exactly (E38 S1 replica) for every current E18 cell, and W0 re-ran 4 cells
with the old module. Classification (High = re-executed, identical R@1 and selection; Medium = single code version in the
merge window; Low = otherwise) is generated after W1 in `PHASE_A_STATISTICAL_AUDIT.md` §4.

## 5. Exit criteria (v1.0 + v1.1)

| Criterion | Status |
|---|---|
| serious data problems identified and handled | yes (A24, A37, A42, A43, A44, A45) |
| important results traceable | yes for new runs (commit + code sha + config hash); nogit rows → re-execution in W1 |
| no unexplained contradiction between main documents | F04 vs P5 explained (superseded runs) |
| tables regenerable from the registry | yes (`make_*`, `current_view.py`, `make_e38_table.py`, `stats_w1.py`) |
| untested hypotheses have concrete experiments | yes (`PHASE_A_HYPOTHESIS_REVIEW.md`) |
