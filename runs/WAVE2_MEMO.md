# V0.2 — End-of-Wave-2 memo (2026-12-12, ~21:10 UTC)

Hardware for all GPU gates: Kaggle RTX PRO 6000 Blackwell (sm120, 95 GB), torch 2.11.0+cu130, offline
(T4 sessions on the available accounts stay QUEUED for hours; see kinh_nghiem QR-A04). Legacy specs L02–L04 name T4.

## Gate results so far
| Job | Gate | Result | Evidence |
|---|---|---|---|
| Z00–Z04, L01 | infra / novelty / baseline | PASS | runs/Z0*/…, runs/L01/… |
| Z03 (Instruct) | G2 harness on Qwen2.5-0.5B-Instruct | PASS | runs/Z03/20261212T201335Z |
| A00, A01 | SOQ theory / exact symmetry on real Qwen | PASS | runs/A00, runs/A01 |
| **A02** | A2 SOQ bounded orbit search | **FAIL** | runs/A02/20261212T191053Z |
| B00, B01 | KCQ schema / native contract | PASS | runs/B00, runs/B01 |
| **B02** | B2 emulator ↔ native NF4 parity | **PASS** (0 unexplained; ranking discrepancy small: 1/24 trials) | runs/B02/20261212T204939Z |
| **C00** | C-G0 CQS bound derivation | **FAIL** (sound, vacuous when composed) | runs/C00/20261212T153322Z |
| **L02** | L-CDQ-1 | **BLOCKED** (P2: synthetic pairs not teacher-eligible) | runs/L02/20261212T201335Z_rtx |
| **L03** | L-AKV-1 | **BLOCKED** (P1: fp16 full-forward vs cached 0.098 > 0.01) | runs/L03/20261212T190852Z |
| **L04** | L-REQ-1 | **BLOCKED** (P1 1.03e-3 > 1e-3; P3 15.4 GB > 14 GB) | runs/L04/20261212T210433Z_rtx |

## Track decisions (V0.2 pruning rules)
- **SOQ: stop.** A02 failed its kill criterion: under GPTQ the plain second-moment sort beats SOQ
  (Δ −0.0069, CI [−0.0139, −0.0019]); under RTN SOQ does not beat identity/random/InvarExplore. A03 pruned.
  Kept as a negative result; SOQ adds +0.010 on top of GPTQ act-order, which is not the claim the gate tests.
- **CQS: stop.** C00 failed C-G0-5 (ITT): sound (0 violations in ~2000 cases + adversarial search) but composed
  coverage 3.75% (0% at int3/int4). C01–C03 blocked. Lead for a future redesign: carry error direction (zonotope).
- **KCQ: continue to B03 only.** Parity is exact, but the fake-quant vs native ranking effect is small
  (regret ≤ 0.04% of score). B03 must show a native-ppl gain at equal bytes or KCQ ends as a parity finding.
- **Legacy CDQ/AKV/REQ: no verdict.** All three are BLOCKED by preregistered preflights, two of them
  (L03 P1, L04 P1/P3) hardware-bound to the T4 protocol; L02 needs a generator revision. Unblocking any of them
  requires an L01-SPEC-1.1 amendment (owner decision; L03's would be post hoc) or T4 access.

## Revised job count
Original plan: 24 jobs. PASS 11 (Z00–Z04, L01, A00, A01, B00, B01, B02); FAIL 2 (A02, C00);
BLOCKED at own gate 3 (L02, L03, L04); blocked/pruned by dependency 7 (A03, C01, C02, C03, L05, L06, L07); READY 1 (B03).
Remaining runnable without an owner decision: **1 job (B03)**.
Conditional on owner decisions: L02, L03, L04 re-runs (each 1 RTX session, ≤ 1 h), then L05–L07 if they pass.

## GPU usage (Kaggle RTX, approx.)
Z03 6 min, Z03-Instruct+L02 15 min, A02 46 min, L03 4 min, B02 4 min, L04 3 min ≈ 1.3 h of the weekly quotas.

## Addendum — Wave 3 (B03), 21:44 UTC
- **B03 gate B3: FAIL — KCQ_ENGINEERING_PARITY_FINDING** (runs/B03/20261212T213242Z). Same bytes for all arms
  (178,913,280 packed), native kernel == emulator bit-for-bit (168 linears; 608,256 gemv outputs). Native ppl
  wikitext / C4: K0 (bnb default) 14.59 / 22.59, K1 (fake-quant-scored refinement) 14.18 / 21.75,
  K2 (native-scored refinement) 14.19 / 21.82. Refinement helps; scoring with native semantics does not.
  No latency difference. KCQ ends as an engineering parity result (B01–B02 PASS stand).
- Final tally (24 jobs): PASS 11, FAIL 3 (A02, B03, C00), BLOCKED at own gate 3 (L02, L03, L04),
  pruned/blocked by dependency 7. Nothing left to run without an owner decision.
