# AGENTS.md — read me first (AI research/coding agents)

1. Read `READ_ME_FIRST.md`, then `handoff/HANDOFF_V10.md` (the hand-off package of Operations Plan §7.2 as ONE file:
   Parts 1–4 = PDF1–4; Process/ alongside), then `research/STATE.md` (phase, next 3 tasks, blockers). Older plans
   (`research/MASTER_PLAN.md` v3, the user's *Master Research Plan v2.0* / *Operations Plan v1.3*) only when needed.
   Keep hand-offs consolidated: a new hand-off REPLACES the previous file (archive it), it never appends Part A/Part B.
2. Evidence policy: every number in a report must come from `research/registry/runs.jsonl` (run_id) or a cited
   source. Levels: [V] verified, [S] supported (dev/limited), [P] pilot/synthetic, [R] reported legacy,
   [H] hypothesis, [L] literature.  Never tune on test sequences; hyper-parameters are chosen on calibration
   sequences only (see `research/PROTOCOL.md`).
3. Code: `hmmloc/` is the source of truth (legacy notebooks `nb_src/`, `nb2_src/`, `diag_src/` are kept
   unchanged for audit). Run `python3 tests/test_hmm_core.py` before any experiment (Gate G0).
4. Dividing work across GPU sessions / CPU sessions / Kaggle accounts: follow `research/reports/CHIEN_LUOC_CHIA_VIEC.md`
   (plan with `research/sched/plan.py`, run with `research/sched/orchestrate.py`; never hand-dispatch). Account policy
   (user, D16): CPU on every granted account in priority order acc21, acc30, acc26, acc14,
   acc15, acc11, then the rest, filling as many accounts as makes the wave faster (D28, D29: 95 CPU + 38 GPU sessions at once); GPU on ALL 19 accounts, 2 L4x4 sessions each (D29; D13 superseded).
   GPU work (L4 x4 / T4): follow `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md` (layered strategy T0–T10,
   runbook, anti-pattern list C4, checklists) BEFORE building any kernel. GPU for descriptor extraction (Kaggle T4/L4, kernels in `kaggle/`). All HMM work runs on CPU from the
   cached feature bank — on CPU sessions or, when faster, on the 48-vCPU VM of an L4x4 session (`build_cpu.py --l4`).
   **User rule D28: among options that give the same exact results, always choose the FASTER one.**
   **User rule D36 (A73): any experiment or pilot over more than 2 cells runs on Kaggle CPU (many sessions in parallel via
   `research/sched/plan.py` + `orchestrate.py`), NEVER on the local container (4 vCPU). Locally: only code, tests and a
   ≤ 2-cell validation run; then write per-cell job lines (`python -m <module> <sub> <ds> <desc>`) and dispatch. Brief
   helper agents the same way from the start.**
   **User rule D37 (A75): never silently accept a slower path to avoid asking. If a quick action would speed a wave up
   (make a dataset public via `datasets metadata --update` with `isPrivate: false`, share data, add an account), do it when
   it is within the granted rights, or ask the user immediately. Datasets that CPU jobs mount are created PUBLIC from the
   start when the licence allows.**
   **Speed procedure D38 (user, 02/12: "3× faster, same accuracy"):** (a) plan every wave with `plan.py --eps 0 --l4`
   (heavy cells → 48-vCPU L4x4 VMs with HMMLOC_PAR ≈ 44, light cells → solo 4-vCPU CPU sessions); never hand-force all
   jobs onto 4-vCPU sessions; (b) after 2× the median job time, replicate stragglers on L4 VMs (D33: first identical copy
   wins, the other is not imported); (c) chain dependent stages automatically (stage 2 dispatched by script when stage 1's
   last output lands), never wait for a human poll; (d) verify ONE kernel really runs within 5 min (A74) and set
   `accounts_used` before the first orchestrator run (A76); (e) reuse validated pilot infrastructure (`research/pilots/
   v8_diag.py` folds / arms) instead of rewriting it per pilot. Secrets (Kaggle tokens)
   are never written to the repo.
   **Lesson A96 (05/12):** before a GPU wave and on the first kernel of every new builder, `kernels pull -m` the pushed kernel
   and check `machine_shape` + `competition_sources` match the target tier exactly; compare requested tier vs granted
   `gpu_names` in `gpu_ledger.jsonl`. Rule out our own code before blaming Kaggle. acc29 and acc16: T4 x2 only.
5. At the end of a work session: update STATE.md, FINDINGS.md, DECISIONS.md, ISSUES.md; commit + push.
