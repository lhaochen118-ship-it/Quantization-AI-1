# Z04_GATE: W1-03 Track-Specific Novelty Boundary & Comparison Plan (G3, novelty admission)

**Status: PASS**

Under V0.2, G3 requires each track to have a precise comparison table and no unresolved obvious equivalence; NO-GO and RETIRE are valid outcomes. Both conditions are met:
- All six tracks have a comparison table: §1–§4 of `NOVELTY_DECISION_V02.md`, and `method_comparison.csv` (172 axis rows).
- Every equivalence found is named and removed from the track's claim.
- The remaining equivalence risks are not obvious ones. Each is assigned to a specific experiment or reading task with a kill criterion.

Dependencies:
- W0-01 Z00 `runs/Z00/20261212T142037Z` (G0 PASS).
- W0-02 Z01 `runs/Z01/20261212T143204Z` (G1 PASS).

GPU: 0.

## Decisions
| Track | Decision | Closest work | Kill / admission condition |
|---|---|---|---|
| SOQ | GO-WITH-REVISION | InvarExplore arXiv:2502.06844 (equivalent on the MLP permutation part) | A02 must beat InvarExplore-style search and second-moment sort at equal compute, and add gain over GPTQ act-order |
| KCQ | GO-WITH-REVISION | llama.cpp k-quant quantizer (equivalent on the storage contract) | B02 must show fake-vs-native ranking disagreement beyond seed noise that activation-quant-aware fake-quant does not reproduce |
| CQS | GO-WITH-REVISION | Budzinskiy et al. arXiv:2503.10251 | C02 must be non-vacuous on a real block, and not dominated by auto_LiRPA on the f_q − f graph |
| CDQ | REVISE | RKD / Jacobian matching (objective); DRQ (solver) | L02 adds an RKD control and keeps the phenomenon test primary; no novelty claim for the loss or the solver |
| AKV | REVISE | OptR arXiv:2608.02691 | L03 adds OptR, Argus and AATC controls; the unread NeurIPS "ODM" paper must be read before L06 |
| REQ | REVISE (high retire risk) | arXiv:2612.13752 | L04 must beat the gate-retraining control in the W2/W3 regime; otherwise RETIRE. OPERA-MoE must be read before L07 |

The legacy archive contains no historical LLM-level source code. It has only three CPU `toy_reference.py` files plus scheduler scripts, so the legacy decisions rest on plan text, toy outputs and current literature.

## Criteria
| id | criterion | passed |
|---|---|---|
| TC-Z04-01 | SOQ: transformation set / objective / group-boundary mechanism / inference graph compared with FPTQuant, SpinQuant, OSTQuant and others; unique mechanism or NO-GO recorded | yes |
| TC-Z04-02 | KCQ: native arithmetic model / emulator parity / code-selection objective compared; contribution boundary explicit (not merely an implementation port) | yes |
| TC-Z04-03 | CQS: assumptions / tightness / compositionality / use compared; distinguished from generic Lipschitz sensitivity and bit allocation | yes |
| TC-Z04-04 | CDQ, AKV, REQ each marked KEEP / REVISE / RETIRE with rationale against current methods and the actual V3.1 source | yes |
| Z04-C5 | No unresolved *obvious* equivalence: every found equivalence is named and excluded from the claims, and remaining risks have assigned resolving experiments | yes |

See `gate_evidence.json` for measurements and artifact hashes.
