# Branch C (CCIPQ) — Wave 0/1 report (agent hand-back, 2026-12-13)

**Branch C stopped at C-G2.** The estimator ranks well but its intervals are not calibrated, so C2-01 is prepared and not launched. Nothing committed; CPU only. Everything is under `/home/user/Quantization-AI-1/tracks/ccipq/`.

**C-G0 (C0-01 novelty audit): NEEDS_REVIEW, I propose PASS with a narrowed claim.**
- Closest prior work: InfoQ (2508.04753), FidelityQ (2610.14934), PRISM (doi 10.1007/s10791-026-10580-5; I could only see snippets), FAMPWQ (2608.24945), plus 2609.07664, 2602.23192 and 2605.17160.
- What is left to claim: an information-loss estimate per source (closed-book recall, context-only facts, context–memory conflict, multi-hop) with calibrated intervals, and a bit allocation that minimises the worst source's loss.
- Risks: this is close to group-DRO over sources, and the PRISM overlap can't be fully checked.
- The harness refused report.md, so the audit report is in `results/ccipq-c0-01/out/` and `state/evidence/C0-01.json`.

**C-G1 (C0-02 benchmark + estimator spec): PASS on re-run r1.**
- The first run (v1) FAILED and is kept in `results_superseded/`. One cause was my bug in pairing the recall and context items. The other was that the multi-hop items scored at chance (0.281).
- I fixed both in a PREREG v1.1 addendum. Thresholds are unchanged, but the addendum needs your review.
- r1 results: no overlap between splits. On the dev synthetic worlds, the lower-bound property held in 12/12 and median Spearman ρ was 0.963.
- On Qwen2.5-0.5B-Instruct, accuracy and its 95% lower bound per stratum:

| Stratum | Accuracy | 95% lower bound |
|---|---|---|
| Closed-book recall | 0.688 | 0.570 |
| Context-only facts | 1.00 | 0.947 |
| Context–memory conflict | 0.948 | 0.897 |
| Multi-hop | 0.740 | 0.660 |

- Every stratum projects at least 2475 usable calibration pairs (the bar is 1024).

**C-G2 (C1-01, 36 held-out synthetic worlds): FAIL.**
- Passed: rank ρ 0.939 [0.929, 0.950]; unseen templates 0.923; permutation null clean; it separates from pooled baselines (margins 0.43 and 0.48); minimax beats pooled allocation on worst-source loss (median 0.192).
- Failed: 90% interval coverage was 0.13 (needs ≥0.80). The estimate is too low in 98.6% of cells, by 0.090 nats on average, while the median interval half-width is only 0.012.
- Failed: the false-safe rate under source shift was 0.085 (needs ≤0.05).
- This meets the plan's kill condition "estimator uncalibrated".

**C2-01: not ready, blocked by C-G2.**
- The code is written and 13/13 tests pass. I checked our quantizers on CPU against the official checkpoints (WikiText-2 perplexity):

| Arm | Ours | Official | Difference |
|---|---|---|---|
| fp (unquantized) | 18.10 | – | – |
| GPTQ W4 | 20.36 | 21.37 | −4.7%, inside the 5% band |
| AWQ W4 | 20.49 | 21.84 | −6.2%, outside the band |
| GPTQ W3 | 33.1 | – | sane vs RTN-W3 75.5 (CDQ's GPTQ gave 376) |

- Under the preregistered rule, the AWQ arm would be INVALID as things stand. The likely cause is that I calibrated on WikiText-2 train, which is the same domain as the test.
- If C2-01 is ever approved it needs a new data asset, `qtri-asset-ccipq`: the CounterFact parquet (sha e271168e…), Qwen2.5-0.5B-Instruct-GPTQ-Int4 and Qwen2.5-0.5B-Instruct-AWQ, plus the existing data and small-Qwen assets. About 1.5 GPU-h.

**Decisions for you:**
1. Review C-G0 and the PREREG v1.1 addendum.
2. Choose how to handle the C-G2 failure. Each option needs a new PREREG and fresh held-out worlds:
 - a bias-corrected estimator tested against the same thresholds;
 - a weaker rank-only claim, which needs owner approval because the plan requires calibrated uncertainty;
 - close Branch C as NO-GO.
3. Rule on the AWQ check, or have me re-run it with C4 calibration.

**Files:**
- In `state/`: `PREREG.md` (v1 hash plus v1.1 hash history), `RESEARCH_STATE.md`, `NEXT_ACTIONS.md`, `selections.json`, and `evidence/` (C0-01, C0-02, C0-02_v1_superseded, C1-01).
- `code/`: copies the akv layout; `bs_fallback.py` is byte-identical, sha 24a3b69d….
- Each job in `results/` and `results_superseded/` has `job_manifest.json` and `gate_evidence.json`.

**Possible memory item (learned this session):** setting OMP/OPENBLAS/MKL threads to 1 made CPU jobs about 100× faster, because the container's CPU is shared with other branches.
