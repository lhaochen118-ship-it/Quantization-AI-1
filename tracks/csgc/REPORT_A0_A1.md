## Branch A (CSGC-KV), V0.4: Wave 0 and Wave 1 done; all three gates pass; A2-01 is ready but not launched

Nothing was committed or pushed. No GPU job was run.

**Gate verdicts:**
- **A-G0 (A0-01): PASS.**
  - I re-checked the old AKV failures against their evidence files: K05_Q −14.8% [−15.7, −14.0] and K05_L −17.1%, both FAIL.
  - Four stale statements are settled by the §8 precedence rule; no conflicts are left open.
  - The new doc splits (8 fit / 8 val / 8 held-out C4 docs, chosen by hash) share 0 docs with AKV's 346.
- **A-G1 (A0-02): PASS as NARROWED-GO, but the risk that the idea counts as obvious is HIGH.** The coordinator/owner must ratify the narrowed claim before A2 runs; citations and the overlap matrix are in `NOVELTY_AUDIT.md`. PREREG csgc-v1 was frozen before any data run.
- **A-G2 (A1-01, CPU synthetic only): PASS.**
  - Correctness checks all pass: the per-chunk bit-identical check is exact, future invariance shows max diff 0, and pack parity is 0.
  - Against the exhaustive oracle, csgc captures 0.961 of the optimum.
  - Against the strongest control (sc_separate), csgc gains +7.40% pooled, with a lower confidence bound of +6.74% over 96 docs. All three strata pass after Holm correction: neg +14.4%, zero +10.4%, pos +3.7%.
  - Harmful-accept fraction is 0.063 / 0.020; the worst cell is +0.21%.
  - Caveat: I designed the synthetic generator myself, and on it static_calib beats rtn by about 62%, against about 24% on real models. A1 is not evidence about real models.

**Disclosures:**
- Before the freeze I ran a timing run and a generator characterization run (seeds 999, 101, 1, 2, 1000, 1001; controls only).
- I ran the gate once on partial data; it showed PASS, and nothing was changed because of it.
- I made two amendments before any outcome run, both recorded in `prereg_lock.json`: a fix to the order of a test hook in the codec, and a fix to a generator crash for rank > 16.

**A2-01:** ready to launch after ratification, not launched.
- Job id `csgc-a2-01-q05`, node A2_01, Qwen2.5-0.5B, 2-bit KV, T=1024.
- Assets: `qtri-asset-data` and `qtri-asset-qwen-small`.
- Estimated 0.5–1.0 GPU h.
- It uses `bs_fallback.py`, a byte-identical copy (sha 24a3b69d…), and checks bs=1 against the batch size it actually used.
- It stops with an error if the asset's C4 file and tokenizer don't reproduce `frozen_splits.json`.
- All 5 tests pass, including an end-to-end smoke run.

**Blockers:**
- No infrastructure blockers.
- Ratification of the narrowed claim is needed before A2-01.
- The coordinator must add the csgc track to `TRACKS` in `ops/qtri.py` and to the job graph (A0_01, A0_02, A1_01 → A2_01).
- The CPU was shared with Branch B, which only slowed the runs.

**Report text:** writing `report.md` was refused, so the report text is this message and `RESEARCH_STATE.md`.

Files are in `/home/user/Quantization-AI-1/tracks/csgc/`:
- `code/`: `jobs.py`, `run.py`, `gates.py`, the `csgc/` package and `tests/`
- `state/`: `PREREG.md`, `RESEARCH_STATE.md`, `NEXT_ACTIONS.md`
- `state/evidence/`: `A0_01.json`, `A0_02.json`, `A1_01.json`; `A0-01/` holds the A0-01 audit outputs, and `A0-02/` holds `NOVELTY_AUDIT.md` and `prereg_lock.json`
- `results/`: `csgc-a0-01/out`, `csgc-a0-02/out`, `csgc-a1-01/out`, each with its job manifest and gate evidence; A1 also has the raw jsonl and logs
