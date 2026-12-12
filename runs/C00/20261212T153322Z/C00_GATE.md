# C00 GATE — C-G0 (sound derivation): **FAIL**

Run: `runs/C00/20261212T153322Z` · seed 20261212 · float64 CPU · thresholds pre-registered in `PREREGISTRATION.json` (written before any run; addendum_1 written before this final run, stricter ITT reading).

## Criteria

| id | criterion | result |
|---|---|---|
| C-G0-1 | 0 violations in-domain (random + adversarial incl. supplementary), tol rel 1e-9 abs 1e-12 | PASS |
| C-G0-2 | 100% of out-of-domain probes NOT_CERTIFIED | PASS |
| C-G0-3 | >=2000 random cases per component/block/composed (ITT), >=100 effective (>=2 evaluations) composed and >=50 per-component adversarial searches | PASS |
| C-G0-4 | median ratio < 1e2 for each single component | PASS |
| C-G0-5 | median composed ratio < 1e3 (ITT: NOT_CERTIFIED = +inf; addendum_1) | FAIL |
| C-G0-6 | all lemma IDs referenced by code are defined in proof_notes.md | PASS |

## Measured bound/error ratios (random cases)

| component | ratio (bound / exact error) | notes |
|---|---|---|
| linear | median 1.12, p90 2.34, max 6.98 (n=2000) | L1; e=0 cases are exact by construction |
| rmsnorm | median 2.12, p90 3.89, max 7.66 (n=2000) | L3 with gain; ratio_gamma_unquantized: median 2.23, p90 3.99, max 7.66 (n=908) |
| softmax_lemma | median 2.05, p90 6.58, max 4.59e+04 (n=2000) | L6/L6b box form; exact-osc tanh: median 2.53, p90 288, max 2.36e+14 (n=2000) |
| attention | median 2.59, p90 39.2, max 306 (n=32000) | L2b+L4-L8b; input-error>0 only: median 5.36, p90 46.9, max 306 (n=24128) |
| swiglu | median 1.23, p90 10.6, max 132 (n=32000) | L2b+L9-L10; input-error>0 only: median 1.53, p90 12.6, max 132 (n=23632) |
| block (ITT) | median 7.22, p90 inf, max inf (n=32000, inf=15136) | coverage 52.7% (oracle ceiling 89.3%, naive 0.0%) |
| block (certified only) | median 1, p90 4.9, max 63.2 (n=16864) | secondary |
| composed (ITT) | median inf, p90 inf, max inf (n=32000, inf=30800) | coverage 3.8% (oracle ceiling 78.2%, naive 0.0%) |
| composed (certified only) | median 31.1, p90 81.8, max 192 (n=1200) | secondary |
| composed_llm_like (ITT) | median inf, p90 inf, max inf (n=8000, inf=6944) | coverage 13.2% (oracle ceiling 100.0%, naive 0.0%) |
| composed_llm_like (certified only) | median 8.07, p90 40.2, max 344 (n=1056) | diagnostic stratum, never gating |

## Adversarial counterexample search (max exact error / bound found; must be <= 1)

| component | searches | max err/bound | violations |
|---|---|---|---|
| linear | 60 | 0.9999 | 0 |
| rmsnorm | 60 | 0.7354 | 0 |
| softmax_lemma | 60 | 1.0000 | 0 |
| attention | 60 | 0.9998 | 0 |
| swiglu | 60 | 0.9999 | 0 |
| composed | 120 | 0.5274 | 0 |
| composed, weights(+input) with backtracking (supplementary, seed 20261213) | 50 (50 with >=1 accepted step) | 0.4366 | 0 |

Notes on the adversarial log: the main-run composed 'input+weights' searches (60) left the certified domain after their first step (lr 2e-3) and so evaluated only their certified base point; they are kept in `raw_adversarial.csv` but not counted as effective. `supplementary_checks.py` re-ran the search with a backtracking signed-gradient rule that stays in the certified domain. The main-run composed input-only searches had to use `llm_like` base cases because no pre-registered case with rho > 0 was certified.

Softmax lemma L6 (exact oscillation) extremal construction attains err/bound = 1.000000 (tight). The box form L6b used inside the certificate reaches 0.9089 on the same construction (it ignores signs) and 1.0000 under gradient search.
Out-of-domain probes rejected: 600/600.

## Coverage by stratum (composed, pre-registered distribution)

- int3: coverage 0.0% (oracle ceiling 48.2%); certified-only ratio n/a
- int4: coverage 0.0% (oracle ceiling 84.3%); certified-only ratio n/a
- int8: coverage 10.7% (oracle ceiling 100.0%); certified-only ratio median 31.1, p90 81.8, max 192 (n=1200)
- rho/||x|| = 0.0: coverage 11.6%
- rho/||x|| = 0.001: coverage 0.0%
- rho/||x|| = 0.01: coverage 0.0%
- qk temperature 1.0: coverage 7.2%
- qk temperature 2.5: coverage 0.0%

## Decision

Soundness: zero violations on every random and adversarial probe; the adversarial search attains err/bound close to 1 for the single-step lemmas (linear 1.000, rmsnorm 0.735, softmax_lemma 1.000, attention 1.000, swiglu 1.000, composed 0.527). Single components: medians linear 1.12, rmsnorm 2.12, softmax_lemma 2.05, attention 2.59, swiglu 1.23. Composed 2-block certificate on the pre-registered distribution: coverage 3.8% (oracle ceiling 78.2%, naive-constant certificate 0.0%), ITT median ratio inf, certified-only median 31.1 (p90 81.8). Failed criteria: ['C-G0-5']. Vacuity comes from the per-token NORM interface between sub-layers/blocks: worst-case directions through attention logits/softmax and the SwiGLU second-order term inflate the propagated radius until the RMSNorm denominator domain is left. This is a non-vacuity FAIL, not a soundness failure.

Consequence (execution policy): C00 FAIL prunes C02/C03 as applicable; per the instructions a C-track failure does not affect A/B/legacy tracks.
