# CDQ — method-claim negative result (DRAFT 2026-12-12)

Audit (no bug): `state/audit_E08.md`. Thresholds/PREREG unchanged (v1.3; single E05 pivot already used → path E, discovery-only atlas).

On held-out mechanism worlds (2 model families, 3 seeds, matched packed bytes and solver budget), the preregistered differential δ²-objective (λD=10, selected on dev; its one pivot) did not reduce DNR versus matched pointwise quantization.

| | ΔDNR (CDQ − pointwise) | rel. DNR reduction (target ≥10%) | reversed seed | Δ pair-sign retention |
|---|---|---|---|---|
| E08_Q (Qwen) | −0.0026 [−0.0094, +0.0038] | 1.1% | s29 (.198 → .254) | +2.64 pp [+2.09, +3.23] |
| E08_L (Llama) | +0.0026 [−0.0002, +0.0055] | −1.4% | s17 (.175 → .193) | +0.74 pp [+0.45, +1.04] |

The method claim is withdrawn; E08 FAIL blocks CG_Q, CG_L, CG_ALL. Secondary (not preregistered as primary): pair-sign retention improved robustly (CIs above 0) — the objective preserves decision signs without reducing the size of the differential error. Atlas results E03/E04/E12/E14/E15 (all PASS, Q and L) remain reportable. E09 may still run as a descriptive cost check; it cannot rescue CG.

## Addendum 2026-12-13 — E09 (descriptive, run despite E08 FAIL; cannot unblock CG)
- **E09_Q (FAIL):** identical bytes (3.148 bits/qweight). WikiText-2 val PPL: GPTQ init 26.81, pointwise 18.69, CDQ finalist 24.12. Macro accuracy: .564 / .599 / .577. Finalist vs GPTQ: PPL −10.0%, macro +1.27 pp; vs pointwise: PPL +29.1%, macro −2.28 pp, worst task −3.0 pp. The differential objective costs general quality relative to the same solver without it.
- Side finding: the teacher-relative pointwise scale solver alone improves GPTQ strongly at identical bytes (PPL 26.8 → 18.7, macro +3.5 pp); novelty unchecked (likely overlaps known post-GPTQ scale refinement).
- **E09_L (FAIL):** identical bytes. PPL GPTQ init 376.4, pointwise 16.12, finalist 21.65 (+34% vs pointwise); macro .453 / .627 / .622. Same pattern as Q. Caveat: GPTQ-init PPL 376 on Llama-3.2-3B W3 is anomalous — verify the GPTQ reimplementation against a standard library before using the side finding; the finalist-vs-pointwise comparison shares the init and is unaffected.
