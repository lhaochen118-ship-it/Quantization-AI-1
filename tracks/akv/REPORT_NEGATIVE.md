# AKV — Q-family main claim negative result (DRAFT 2026-12-12)

Audits (no bug): `state/audit_K04_Q.md`, `state/audit_K05_Q.md`. Thresholds/PREREG unchanged; the single plan-§09 solver rescue (addendum 2026-12-12 b, akv-v2-regsolver, λ=0.01, m=32) was used.

**AKV (antagonistic K/V error compensation) at 2-bit, Q family.** Preregistered causal per-instance selection of V codes given frozen quantized K, fitted on past queries only, so V error cancels K error. 64 held-out documents, identical bytes.

- **What worked:** cancellation is real. Coupled beat RTN by +12.4% [11.8, 13.0], the OptR-style separate-target control by +9.7% [9.3, 10.2] (below the 0.10 threshold), the shuffled-target placebo by +8.6% [8.3, 9.0], and joint K/V STE by +13.5% (STE itself −1.3% vs RTN).
- **What failed (A05):** static per-(layer, head) range calibration, fitted offline at zero runtime cost, beat coupled by 14.8% [14.0, 15.7] (+23.7% over RTN).

| Arm | nmse | K err | V err | cross |
|---|---|---|---|---|
| rtn | .0632 | .0404 | .0223 | +.0005 |
| coupled (λ=0.01) | .0553 | .0404 | .0311 | −.0162 |
| static_calib | .0482 | .0395 | .0123 | −.0037 |

- **Why:** AKV gains through a negative cross term while increasing V error; static clipping nearly halves V error itself. Combining them was not preregistered and is not claimed.
- **Earlier failure:** with λ=0 the solver overfit the probe queries (−15% to −54%, K04_Q v1); the λ rescue fixed that but not the gap to calibration.
- **Takeaway:** at 2-bit on this codec, grid choice matters more than code shaping. Future AKV work must start from a calibrated grid under a new preregistration.

Q main claim stops. Blocked: K06_Q, K07_Q, K09R_Q, K09T_Q, KG_Q, K13_Q, K14_Q, K15_Q. Still eligible: K17_Q (diagnostic). K03_L is DAG-eligible but awaits an owner decision (same frozen candidate and thresholds, no new rescue).

## Addendum 2026-12-13 (owner-approved runs after the Q verdict)
- **K03_L PASS (Llama-3.2-3B):** the negative-cross-term structure replicates on a second family (head-doc fraction with negative cross: b2 .38, b3 .47, b4 .49; identity 2.1e-8).
- **K17_Q PASS (diagnostic):** cancellation survives the output projection and GQA mixing (projected nmse coupled .0569 vs RTN .0647 vs separate .0636; projected cross −.0179 vs +.0008). The mechanism is real end-to-end; the claim fails only against static range calibration.
- K04_L/K05_L not run (owner decision pending; frozen candidate, no new rescue).
