## Branch B (FQGQ): the synthetic falsification gate B-G2 failed, so B stops before any GPU job and B2-01 is pruned

Wave 0 passed and Wave 1 was run in full (CPU only, in this container). Nothing was committed or pushed.

**Gate verdicts**
- **B-G0 (B0-01 prior-art audit): PASS, narrowed GO.** I'd like you to review it. Most of FQGQ is already published:
- The metric G (block pullback Fisher, the same as the full-model KL Hessian) is covered by YAQA (ICML 2026), OAC and GuidedQuant.
- Steering error into low-sensitivity Fisher directions is RSAVQ (NeurIPS 2025); input-nullspace projection is Q2N.
- The lattice, Hadamard and Fisher-sensitivity pieces are excluded.
- The only remaining gap is finite-radius curvature control inside integer-code selection, plus value beyond a Kronecker (YAQA-style) metric.
- I added two mandatory controls: a YAQA-style Kronecker metric with the same coordinate-descent solver, and GPTQ plus that solver.
- The audit is targeted, not exhaustive. I found no paper for WarpQuant, and FAMPWQ's EMNLP venue is unverified.
- **B-G1 (B0-02 spec): PASS.** It states the local bound, its assumptions and the trust region; L is estimated, not proven, and there is no global claim. 10/10 unit tests pass. The first gate run said FAIL because my spec checker looked for a literal string; that record is kept and the checker fixed, with no threshold change.
- **B-G2 (B1-01): FAIL.** The run covered 40 cells × 20 seeds plus the invariance and exhaustive-oracle tests, in 5,845 s.
- **Prediction (G2a): FAIL.** The metric itself predicts well: Spearman 0.82–0.97 in every cell with curvature κ ≤ 1. But the preregistered guard trips: the curvature certificate counts 0 of 36 nonlinear cells as local (ratio 3.3–104 against a limit of 0.5).
- **Coverage (G2b): PASS.** Coverage is 1.000 in every cell, but the bound is far too loose to be useful.
- **Discrete wins (G2c): FAIL.**
  - The candidate's lower confidence bound is above 0 in 0 of 14 predeclared win cells; mean paired gain is −0.72.
  - The YAQA-style Kronecker control is the strongest control in 13/14 cells, and the candidate's own no-curvature ablation beats it in 8/14.
  - The one piece not covered by prior art, the curvature control, is the part that makes results worse.
- **Validity:**
  - Bytes are identical across arms (640 bits).
  - The basis-invariance residual is ≤ 8.5e-11 with Kendall τ = 1.
- **B-G3:** not run; pruned.

**B2-01 is not ready and should not be launched; it needs 0 GPU hours.**
- The protocol is frozen in the PREREG, and `jobs.py` lists it with assets `["qtri-asset-data","qtri-asset-qwen-small"]`, a 1.5 h estimate and `needs ["B-G2.pass"]`, which will never be set.
- `fqgq/llm.py` refuses to run.
- `bs_fallback.py` is copied byte-identical (sha256 24a3b69d…ea71f).
- Separately, the preregistered offline-time criterion (sketch ≤ 1.5× GPTQ time per block) would very likely have failed anyway.

**Blockers:** none on infrastructure. Restarting Branch B needs owner approval for a new hypothesis, a new PREREG and fresh seeds.

**Run notes:**
- The first B1 launch was aborted because of CPU thread oversubscription, then relaunched identically; the partial output is kept.
- I looked at a 2-seed smoke run for debugging after the PREREG freeze; no threshold changed.
- The CPU is shared with other agents, so runs were slow.

**Files** (all under `/home/user/Quantization-AI-1/tracks/fqgq/`):
- `state/`: PREREG.md (fqgq-prereg-v1), SPEC.md, novelty/B0-01_audit.md, RESEARCH_STATE.md, NEXT_ACTIONS.md
- `state/evidence/`: B0-01.json, B0-02.json, B0-02_checker_bug_v0.json, B1-01.json, PREREG_FREEZE.sha256, B1-01_code_at_launch.sha256
- `code/`: jobs.py, gates.py, run.py, tests/, and fqgq/{quant,geometry,solvers,synth,report,llm,bs_fallback}.py
- `results/fqgq-b0-01/out`, `results/fqgq-b0-02/out`, `results/fqgq-b1-01/out`: each has job_manifest.json, gate_evidence.json, report.md, meta.json, raw jsonl, stdout/stderr and SHA256SUMS.txt
- `results/fqgq-b1-01/aborted_run1_thread_oversubscription/`

**Memory:** I only read the memory notes; nothing new needs saving.
