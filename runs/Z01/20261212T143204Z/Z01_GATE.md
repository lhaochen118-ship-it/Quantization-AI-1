# Z01_GATE — W0-02 Targeted Full-Text Prior-Art Audit (G1, novelty screen)

**Status: PASS**. The audit is complete: every new track has a recorded decision, its closest works, the comparisons it requires and its open questions.
**Decisions:** SOQ = GO-WITH-REVISION, KCQ = GO-WITH-REVISION, CQS = GO-WITH-REVISION.
None of the three tracks is novel as originally worded. Each one passes only on a narrower mechanism, and each has a stated kill criterion that is checked at its Wave-2 gate.

Date: 2026-12-12 (UTC). Dependencies: none (Wave 0).
Artifacts:
- `PRIOR_ART_MATRIX.csv`: 49 rows.
- `closest_work_notes/`: 18 notes.
- `novelty_gate.json`
- `search_log.md`
- `sources_retrieved.csv`: sha256 of every file retrieved.
- `job_manifest.json`
- `gate_evidence.json`

## Reading honesty
- `read_level` in the matrix records what was actually opened:
  - `fulltext` means the PDF was downloaded and the method section was read. In some cases this was targeted reading of the relevant sections, and the note says which ones.
  - `abstract` means only the arXiv abstract page was read.
  - `code` means source files were read.
  - `unread` means the work was not read at all.
- **Unread:** MixNLQ. neurips.cc is blocked in this session and no arXiv or OpenReview copy was found. Only a search-engine excerpt of its abstract was seen.
- DPQ: only the repository README was read. The code files were not, because GitHub API access is not enabled.
- GPTQ act-order code: not opened. It is described here from survey arXiv:2608.25188.
- PQF: abstract only.

## TC-Z01-01: Function-preserving transforms (SOQ)
Equation-level overlap of each SOQ component with the closest work:

| SOQ component | Exact? | Changes weight-group boundaries? (weight-only, groups along input dim, size g) | Closest prior art | Overlap |
|---|---|---|---|---|
| MLP / gated-MLP hidden permutation (gate,up rows; down cols) | yes | yes (down_proj only) | InvarExplore Eqs 8-11 + Alg.1 (OPT); TP-Aware Dequant (absorbs act-order perm into up); PermuQuant (absorbed sort, DiT) | **equivalent** (InvarExplore) |
| Residual-stream permutation (RMSNorm gain, embed, q/k/v/gate/up/lm_head input cols; o/down output rows) | yes, no gain folding needed | yes: q,k,v,gate,up (+lm_head) of every layer, through one shared permutation | SpinQuant R1, QuaRot, FPTQuant T_r (continuous rotations that contain permutations); no permutation search found | partial |
| Whole-head GQA-consistent permutation (Q heads within group, KV heads + their query groups, O cols) | yes | only if g > head_dim | FPTQuant (per-head transforms, GQA repetition) | partial; **no-op for g = head_dim = 128** |
| Within-V-head dim permutation (V rows, O cols of all query heads of the KV group) | yes | only if g < head_dim | FPTQuant T_v (any invertible per-head matrix), SpinQuant R2 | partial (special case of T_v) |
| Within-Q/K-head dim permutation | no, RoPE ties dims to frequencies; only per-pair 2x2 ops are exact | no (output rows never change input-dim groups) | FPTQuant T_k (Thm 3.1) | equivalent / void |
| Objective: change group membership so the group-quant error falls | n/a | n/a | PQF (2021, VQ), DuQuant zigzag, RPTQ/Atom, PermuQuant, Permutation-COMQ, survey 2608.25188 s6.2 | **not novel as a lever** |

Deployment overhead:
- InvarExplore, PermuQuant, RPTQ (fused), Atom (fused), TP-Aware (MLP) and SOQ add no inference ops.
- GPTQ act-order adds `g_idx` metadata or a reorder step.
- DuQuant, FlatQuant, QuaRot/SpinQuant R3/R4 and FPTQuant's online parts add online ops.

Conclusion: generic permutations and rotations are not called novel. What remains of SOQ is a coupled-orbit, group-boundary-aware partition objective with Π_res shared across all layers, plus Π_ffn, run as a bit-exact add-on. It is not equivalent to InvarExplore, which searches only the MLP orbit with random proposals. The novelty is thin, so kill criteria are set (see `novelty_gate.json`).

## TC-Z01-02: Low-bit reconstruction and code refinement (KCQ boundary)
Names resolved:
- SRR = arXiv:2602.02001 (Structured Residual Reconstruction).
- LC-QAT = arXiv:2606.10531.
- DRQ = arXiv:2610.11226 (Distributionally Robust Quantization).
- MixNLQ = NeurIPS 2026 poster 153190 (unread).
- "Beyond-4-bit recovery" = arXiv:2610.28537, "Beyond 4 bits: Data-Centric PTQ and Recovery". This is the best title match; the plan gives no ID.

Exclusion boundary: KCQ excludes all of the following.
- Generic rank-residual branches (SRR).
- VQ and VQ-QAT (LC-QAT, Beyond-4-bits).
- Non-linear grids (MixNLQ), unless the grid is the native kernel's own mapping.
- Robust or recovery refinement (DRQ, codebook distillation).

DRQ, GPTQ, AWQ and CoreQ show that "change codes only, keep the format" is established. That is true even when the format is the exact storage format, since llama.cpp's own k-quant quantizer re-derives codes under the 6-bit-quantized sub-scales.
A2Q and AXE already optimise weights under accumulator-width contracts.

KCQ's remaining mechanism is code selection through a bit-accurate emulator of the native **dot-product** contract, plus a pre-registered test of fake-vs-native ranking reversal. The contract covers:
- activation requantization (Q8_K);
- intermediate fp16 rounding of q·s (Marlin);
- epilogue scale application and rounding.

## TC-Z01-03: Target-aware calibration (all tracks)
DPQ (arXiv:2608.21019) changes only the calibration texts, mixing high-"doubt" examples with anchors; the quantizer and the inference path stay the same.

Exclusion boundary: no track may claim gains from selecting calibration data. Calibration sets are fixed and hashed across arms.

FAQ (arXiv:2601.11200) and SARQC (arXiv:2605.05693) were seen only as search snippets and were not read.

## TC-Z01-04: Formal stability and kernel semantics
Nearest works:
- **CQS: Budzinskiy et al.**, arXiv:2503.10251. Mixed-precision forward error and condition numbers for RMSNorm, SwiGLU, softmax and attention (local Lipschitz) and for deep residual composition. It is first-order and a-priori.
- **CQS: QEBVerif / zonotopes.** Sound differential bounds, but for ReLU FFNs only.
- **CQS: Runtime-certified quantized attention.** Local per-head bounds with a fallback.
- **CQS: auto_LiRPA.** Generic bounds on transformer graphs. This is an **unresolved equivalence risk**, because it could bound the graph f_q − f directly.
- **CQS: HIGGS linearity theorem.** This is the expected-case sensitivity / bit-allocation boundary that CQS must not collapse into.
- **KCQ: Integer Alibi.** INT8 kernel divergence is localised to scale application and output rounding, at most 1 bf16 ulp. This is a strong prior that the effect sizes are small.
- **KCQ: other contract-aware work.** Bit-exact inference emulation (arXiv:2606.00279), the Marlin and llama.cpp contracts (read in code), HAWQ-V3, and Jacob et al.

Exact similarities, open questions and required comparisons are listed per track in `novelty_gate.json`.

## Criteria evaluation
| id | criterion | passed |
|---|---|---|
| Z01-C1 | Each track has a decision (GO / NO-GO / GO-WITH-REVISION) | yes |
| Z01-C2 | Each GO-type track states ≥1 mechanism not equivalent to its closest work | yes (SOQ: Π_res + coupled-orbit partition objective; KCQ: full dot-product-emulator objective + ranking-reversal test; CQS: sound non-asymptotic instance certificate + filter use) |
| Z01-C3 | Equivalent sub-mechanisms named explicitly, not claimed novel | yes (`not_novel_components` per track) |
| Z01-C4 | TC-01..04 each covered with read levels recorded honestly; unread items marked | yes |
| Z01-C5 | Required comparisons and unresolved items listed per track | yes |

## Risk ranking (conservative)
1. **SOQ: highest novelty risk.** The core lever is textbook, and InvarExplore is equivalent on the MLP part. SOQ survives only if Π_res and a structured objective add measurable gain over InvarExplore and sorting.
2. **KCQ: high empirical-null risk.** Contract discrepancies may be about 1 ulp. If activation requantization is the only binding field, KCQ collapses into W4A8-aware PTQ.
3. **CQS: vacuity risk and the auto_LiRPA equivalence risk.** The derivation itself is not novel. Its use as an instance certificate and filter is.
