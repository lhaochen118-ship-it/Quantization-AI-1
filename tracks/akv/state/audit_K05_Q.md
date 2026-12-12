# Audit K05_Q (2026-12-12): verdict GENUINE FAIL (no bug)

Scope: audit only. No threshold, PREREG or code changes. Evidence: `evidence/K05_Q.json`, shard `results/akv-k05-q-b2` (cfg and per-row jsonl).

## Checks
1. **Config propagation: OK.**
   - `selections.json` holds K04_Q.m=32, λ*=0.01 and candidate akv-v2-regsolver.
   - The shard cfg has m=32, lam=0.01 and candidate akv-v2-regsolver.
   - The evidence candidate_version matches the newest candidate; stale_shards_excluded=[].
   - `TraceRunner.sim` injects λ into every DISCRETE arm (coupled, separate, origkey, shuffled, ridgepolish).
   - coupled and coupled_l0.01 give identical rows (NMSE 0.05533), so λ=0.01 actually reached the candidate.
2. **Same split: OK.**
   - All 10 arms are evaluated on the same 64 docs (48 fresh C4 dev docs, skip 64, plus 16 synthetic seed-29 docs), with 640 rows = 64×10.
   - Contrasts are paired per doc.
   - static_calib range factors are fitted on 8 fit-split docs (sha%4∈{0,1}), which are disjoint from eval. No eval leakage.
3. **Measurement: OK.**
   - The decomposition sums: nmse ≈ ek + ev|k + cross for every arm.
   - ek is identical (0.04037) for all arms on the RTN K grid, as designed.
   - 0 probe violations. Bytes are identical by construction (PREREG line 9).
4. **Gate logic: OK.**
   - Strongest control = lowest mean among {separate 0.0613, origkey 0.0618, static_calib 0.0482}, which is static_calib, exactly as PREREG A05 lists it.
   - Addendum (b) "same-λ control" does not remove static_calib. It is λ-free (RTN codes at runtime) and is explicitly in the A05 set.
   - Result: gain −0.148 [−0.157, −0.140], so FAIL.
5. **Robustness of the verdict.** Even if static_calib were excluded, coupled vs separate = +0.097 [0.093, 0.102] < 0.10, still FAIL. The verdict does not hinge on any judgment call.

## Mechanism (per-arm means: nmse / ek / ev|k / cross)

| Arm | nmse | ek | ev\|k | cross |
|---|---|---|---|---|
| rtn | 0.0632 | 0.0404 | 0.0223 | +0.0005 |
| static_calib | 0.0482 | 0.0395 | 0.0123 | −0.0037 |
| separate | 0.0613 | 0.0404 | 0.0207 | +0.0002 |
| coupled λ=0.01 | 0.0553 | 0.0404 | 0.0311 | −0.0162 |
| coupled λ=0.1 | 0.0555 | 0.0404 | 0.0269 | −0.0117 |
| ridgepolish | 0.0549 | 0.0404 | 0.0326 | −0.0181 |
| shuffled | 0.0606 | 0.0404 | 0.0238 | −0.0036 |
| joint STE | 0.0640 | 0.0435 | 0.0273 | −0.0068 |

- AKV works as designed: it buys a negative cross term (−0.016), larger than the extra V error it accepts (+0.009 vs RTN).
- Static range calibration instead nearly halves the V error itself, on the same bytes. Its gain comes almost entirely from V clipping; the K error drops only 2%.
- The two effects are different levers. Combining them (coupled refinement on the clipped grid) was not preregistered and cannot be claimed or rescued now.

## What PREREG says follows
- A05 FAIL. The single plan-§09 solver rescue is consumed (addendum b: "the only solver rescue… no new rescue, λ or solver variant will be opened"), so **the Q-family main claim stops**. The candidate akv-v2-regsolver is not promoted.
- **Blocked (need K05_Q PASS):** K06_Q, K07_Q, K09R_Q, K09T_Q, KG_Q, and the Q main-line Wave-2 nodes (K13_Q, K15_Q). K14_Q is also blocked, because its prerequisites include K05.
- **Still dispatchable (diagnostic, negative allowed):** K17_Q (needs only K03_Q and K04_Q, both PASS). A negative-results report is allowed now.
- **L family:** K03_L is DAG-eligible (K02 PASS), but the priority policy held it behind K06_Q and K08, and K06_Q is now blocked. This failure is not family-specific: static calibration dominates a codec-level mechanism. Running L is therefore an owner or coordinator decision, not automatic. If run, it uses the same frozen candidate and thresholds, with no new rescue. Per plan, "no improvement across 2 families" stops the main claim outright.
- **Jobs to requeue:** none.
