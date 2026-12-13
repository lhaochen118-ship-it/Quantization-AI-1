# CDQ — Next actions

0. RE-RELEASE code (generator v2, PREREG v1.2). Mark cdq-e02-m0 and cdq-e03q-w2/-w3/-w4 outputs STALE; re-run cdq-e02-m0
   (now also needs qtri-asset-llama32-3b for the screen), then cdq-e03q-w2/-w3/-w4. E01 stays valid.
1. Wave 1 dispatch (orchestrator): E01 → E02 → E03_Q (w2/w3/w4 in parallel) → E05 (4 shards) → E06 (9) ∥ E07 (3).
   Check `cdq-e02-m0/out/smoke.json → cells.gptq.solver_smoke` first (time, VRAM, acceptance) and re-estimate est_h.
2. After E05.lambda_D and E07.solver are locked: E08_Q (s29, s43; s17 reused from E05 if solver = code), E08_L
   (s17/29/43), E09_Q/L, and as Type-2 slots allow: E03_L, E04_Q, E04_L, E12_*, E14_*, E15_*.
3. CG_Q/CG_L: review the NEEDS_REVIEW evidence (proposed status = prerequisites PASS + E08 targets ≥ 10% DNR / ≥ 2 pp
   retention with CI > 0 + E09 non-inferiority). A CG_Q pass opens E10, which needs a Qwen2.5-7B-Instruct asset
   (not in the asset list); a CG_L pass opens E11, which needs Llama-3.1-8B-Instruct or an approved replacement.
4. Wave 2 still to code: E10/E11 (scale; reuse the E08 runner with the new model once assets exist), E13B/E13
   (strong baselines + Jacobian-matching / QDPO controls), E16 OOD generator, E17, E20.
5. If E03_Q FAILS on teacher eligibility: revise the generator on fit/dev only, bump the PREREG version, rerun E02/E03.

## 2026-12-12 (v1.3)
1. Run cdq-e05v2-pw, cdq-e05v2-ld1, cdq-e05v2-ld3, cdq-e05v2-ld10 (est 1.5 h each, 6.0 h GPU), then gate E05.
2. PASS → release E06/E07 with inherited v13 objective. FAIL → stop method claim, path E.

## 2026-12-13 FINAL
1. Gate E09_Q/E09_L (descriptive only; cannot unblock CG). Then close CG_Q/CG_L/CG_ALL as FAIL (reason E08).
2. Write the atlas report (E03_Q/L, E04, E12, E14, E15).
3. If continued (new PREREG): relevant-only objective, λ selected with the SAME solver used at test, both-solver, primary = pair-sign retention; investigate Q n2048 instability first.
- 2026-12-13: E09_Q/L done (FAIL, descriptive). Before any reuse of the side finding, verify GPTQ init on Llama-3.2-3B W3 (PPL 376) against a standard GPTQ library.
