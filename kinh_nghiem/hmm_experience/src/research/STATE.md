# STATE (update at every session end) — last update 2026-12-06 ~06:30 UTC (hand-off v10)

Full hand-off: `handoff/HANDOFF_V10.md` (Part 0 = V10–V13, new; v9 archived in `handoff/archive_2026-12-06/`).
All V10–V13 waves done and scored at full coverage (F80, F81). Method unchanged (H35v4). V13 TRACE NO-GO (D49).
**Next 3 tasks (need user approval):** (1) paper 1 + T-RO; (2) learned / spatially correlated nuisance model for TRACE,
validated on an extended R3 first (new addendum L); (3) fix the mexp2 cost model (A98). **Blockers:** none running;
weekly GPU quota low on several accounts.

---
(previous state below)
# STATE (update at every session end) — last update 2026-12-05 ~15:00 UTC (wave v13rest scored)

**Wave v13rest (remaining cut cells, L4 solo VMs):** 178/183 sessions collected; 5 boreas:all mexp2 jobs killed at the
Kaggle 12 h cap (A98). Full re-score: F79 — verdicts as F72–F78; or3 GO 6/8 (thin), everything else as before.
**Next 3 tasks:** (1) only if wanted: rerun the 5 capped jobs after A98 fixes (result JSON before extras; ≈ 10 h on L4);
(2) edge-exact TRACE estimator on real data (P-I5 transfer); (3) evidence-strength figure for the paper.
**Blockers:** none for (2)/(3); (1) needs the A98 code change.

---
(previous state below)
# STATE (update at every session end) — last update 2026-12-05 ~02:00 UTC (night wave V10/V11/V12 scored)

**Night wave 04→05/12 (hard stop 23:50 UTC, drain to 00:40):** 2,466 jobs planned; ~2,300 collected; 151 never pushed;
23 sessions cancelled at the drain deadline. Scored with locked rules: F72–F78 (FINDINGS). Method unchanged (H35v4, D45).
GO: R3 synthetic P-I1/2/3/4/5 (F71, F71b), V12-N P2 (F76), W1 predictions (F78), V12-G gate on multi-scale (F74), or3
(4 cells only, F73). NO-GO: or2, zl, V10-C fusion (incl. ms, BoQ), V12-T, V12-inn.
**Next 3 tasks:** (1) finish the cut cells (151 jobs, ~48 L4-VM h ≈ 2 h on 38 slots; quota reset 00:00 UTC);
(2) edge-exact TRACE estimator on real data (transfer of P-I5); (3) evidence-strength figure (gain vs single-image R@1
over all V9–V12 cells) for the paper. **Blockers:** GPU quota; verify pushed GPU metadata first (A96, AGENTS.md).

---
(previous state below)
# STATE (update at every session end) — last update 2026-12-04 ~13:45 UTC (hand-off v9)

Full hand-off: `handoff/HANDOFF_V9.md` (Part 0 = new in v9; v8 archived in `handoff/archive_2026-12-04/`).

**04/12 chiều — hand-off v9.** PROTOCOL v8 fully SUPPORTED: C7 4/4 primary cells (megaloc +0.0059 [+0.0034, +0.0091]; F68b, D44)
+ H53. V9-4 step 2 complete 22/22 (NO-GO unchanged). V9-2 boreas:g1 caseseq done. sVPR E53 20/20, UniPR-3D E53 15/18
(cmu x3 pending stage 3; un-nord-b on T4). V9-9 GPU timing done (CaseVPR 13.2 ms/frame vs netvlad 1.9 + HMM 5.3).
Ops lessons A92 (OOM hang fixed in par.py) and A93 (scratchpad loss, COMPLETE != job ok, GPU quota 30 h/week).

**Next 3:** 1. finish UniPR-3D (3 cmu cells + un-nord-b), rerun v9_sota_compare.py, V9-9 Pareto table. 2. Paper 1 + T-RO. 3. V10 if approved.

---

**04/12 ~01:40 UTC — hand-off v8 (user stop).** Nothing local is running; no scheduled tasks. Full state, unfinished items and
resume commands: `handoff/HANDOFF_V8.md` Part 3. V9 verdicts: F60–F67, D42–D43; report `ke_hoach/BAO_CAO_V9.md`.
- PROTOCOL v8 (G4, NCLT) locked; H53 SUPPORTED (+0.0143 [+0.0123, +0.0163], `research/pilots/out_v8/g2/g4_nclt_v8/h53/H53.md`);
  C7 pending the megaloc cell (`acc07/hmm-l4cpu-w22-003`).

**Next 3:** 1. import megaloc, score C7 (stats_v8.py), F68/D44. 2. Paper 1 + T-RO. 3. V10-1 (emission-level multi-map fusion) if approved.

---

**03/12 — hand-off v7 (session end). Nothing is running on Kaggle; no agents, no scheduled tasks.**

**Phase.** The final method H35v4 is confirmed on 7 pre-registered never-evaluated sets. The latest are:
- G1, PROTOCOL v6: C5 and H49 SUPPORTED (F58).
- G3, PROTOCOL v7: C6 16/16 and H50 SUPPORTED, pooled +0.0196 vs CaseVPR calibrated; night +0.034 (F59).

**Same-descriptor comparison with CaseVPR end-to-end, ΔR@1 of the HMM:**
- seen cells: +0.020 (F57);
- G1: +0.0029 (F58);
- G3: +0.0196 (F59).

**Other results:**
- V8 pilots: all negative or not GO (F56).
- P10 calibration-gated geometry: NO-GO. NetVLAD gains on every dataset; SALAD gate unstable (`V8_PILOTS.md`).

**Venue assessment (`HANDOFF_V7.md` Part 4):**
- RA-L / ICRA / IROS: ready.
- T-RO: after one more round.
- A\*: not yet.

**Proposed thesis for an A\* paper:** "evidence, not inference" (I1–I4). Experiment portfolio V9-1 … V9-9, each with gates.

**Next 3:**
1. Paper 1 (RA-L / ICRA / IROS) with the F57–F59 headline.
2. V9 tier 1, if the user approves:
   - V9-1: structure vs learning with equal data;
   - V9-2: HMM on CaseVPR sequence descriptors;
   - V9-3: filter-in-the-loop emission learning pilot;
   - V9-4: cross-map error-correlation diagnostic;
   - V9-5: hierarchical geometry gate on stored P10 outputs.
3. V9-8: never-evaluated data outside Boreas, plus PROTOCOL v8.

**Blockers:**
- Kaggle tokens must be re-created in `$SP/secrets/accounts.tsv` in a new container. Rotate the 20 tokens pasted in chat.
- No clean confirmation data outside the remaining Boreas routes.
