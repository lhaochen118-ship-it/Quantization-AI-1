# Audit K05_L (2026-12-13): verdict GENUINE FAIL (no bug)

Scope: audit only. No threshold, PREREG or code changes. Evidence: `evidence/K04_L.json` and `evidence/K05_L.json`; shards `results/akv-k04-l-b2` and `results/akv-k05-l-b2`.

## Checks
1. **Frozen candidate and selection propagated: OK.**
   - The K04_L shard ran the same pre-declared addendum-(b) protocol (rescue_lams [0.01, 0.1], candidate akv-v2-regsolver). That is not a new rescue.
   - It selected m=32 and λ*=0.01:
     - select-half gains for m32 are 0.078 at λ=0.01 and 0.075 at λ=0.1;
     - the eval-half discrete gain is 0.082.
   - `selections.json` holds K04_L.m=32, λ=0.01 and candidate akv-v2-regsolver. The K05_L cfg is M2, bits 2, m 32, lam 0.01, same candidate.
   - Evidence candidate_version matches; stale_shards_excluded=[].
   - coupled and coupled_l0.01 rows are identical, so λ reached the candidate.
2. **Same split: OK.**
   - 640 rows = 64 docs × 10 arms; every arm has the same 64 doc ids, and contrasts are paired.
   - static_calib is fitted on fit-split docs only.
   - 0 probe violations in every arm. ek is identical (0.0731) across the RTN-K-grid arms, as designed.
3. **Gate logic: OK.**
   - The strongest control is the lowest mean among {separate .1039, origkey .1044, static_calib .0848}, which is static_calib (PREREG A05).
   - Without static_calib, coupled vs separate is +4.5% < 10%, so it still FAILs. The verdict is robust.

## L per-arm means (K05_L, 2-bit, M2)

| arm | nmse | ek (K) | ev\|k (V) | cross |
|---|---|---|---|---|
| rtn | .1072 | .0731 | .0335 | +.0006 |
| static_calib | .0848 | .0730 | .0158 | −.0040 |
| separate | .1039 | .0731 | .0307 | +.0002 |
| origkey | .1044 | .0731 | .0312 | +.0002 |
| coupled (λ .01) | .0992 | .0731 | .0399 | −.0137 |
| coupled λ .1 | .0994 | .0731 | .0366 | −.0103 |
| ridgepolish | .0988 | .0731 | .0410 | −.0153 |
| shuffled | .1037 | .0731 | .0352 | −.0046 |
| joint STE | .1125 | .0776 | .0460 | −.0111 |

Key gains, as relative NMSE reduction with 95% CI:

| contrast | gain | CI |
|---|---|---|
| coupled vs rtn | +7.4% | [6.9, 7.9] |
| coupled vs separate | +4.5% | [4.2, 4.8] |
| coupled vs shuffled | +4.3% | [4.1, 4.5] |
| coupled vs static_calib | −17.1% | [−17.8, −16.4] |
| static_calib vs rtn | +20.9% | |
| coupled vs joint | +11.8% | |

The mechanism replicates the Q family. AKV buys a negative cross term while increasing V error. Static range calibration nearly halves V error, and K error is unchanged. The effect is the same direction in both families, but smaller in L.

## What follows (plan §09 / PREREG)
- **A05 FAILs in both families.** Each family got the one rescue protocol, and both are consumed. The plan §09 kill condition, "no improvement across 2 families", is met: **the AKV main claim stops entirely.**
- In both families the candidate fails against the preregistered strongest control. Positive gains vs RTN and separate are secondary or descriptive and do not count as "improvement" under the primary contrast.
- KG_L needs K05_L, K06_L, K07_L, K09R_L and K08 (gates.py FAMILY_GATES). With K05_L FAIL and its descendants blocked, KG_L cannot PASS. KG_Q likewise cannot pass, so KG_ALL cannot pass.
- These are review nodes. The orchestrator may record them as FAIL/BLOCKED with this audit and `audit_K05_Q.md` as the reason. They should not be dispatched as compute.
- **Blocked:** K06_L, K07_L, K09R_L, K09T_L, KG_L, K13_L, K14_L, K15_L. The same Q nodes are also blocked, and K10/K12 depend on KG.
- **Still allowed:** K17_L (diagnostic; needs only K03_L and K04_L, both PASS) and the negative-results report.
- **Jobs to requeue:** none.
