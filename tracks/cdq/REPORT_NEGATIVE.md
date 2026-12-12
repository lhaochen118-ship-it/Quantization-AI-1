# CDQ — method-claim negative result (DRAFT 2026-12-12)

Audit (no bug): `state/audit_E08.md`. Thresholds/PREREG unchanged (v1.3; single E05 pivot already used → path E, discovery-only atlas).

On held-out mechanism worlds (2 model families, 3 seeds, matched packed bytes and solver budget), the preregistered differential δ²-objective (λD=10, selected on dev; its one pivot) did not reduce DNR versus matched pointwise quantization.

| | ΔDNR (CDQ − pointwise) | rel. DNR reduction (target ≥10%) | reversed seed | Δ pair-sign retention |
|---|---|---|---|---|
| E08_Q (Qwen) | −0.0026 [−0.0094, +0.0038] | 1.1% | s29 (.198 → .254) | +2.64 pp [+2.09, +3.23] |
| E08_L (Llama) | +0.0026 [−0.0002, +0.0055] | −1.4% | s17 (.175 → .193) | +0.74 pp [+0.45, +1.04] |

The method claim is withdrawn; E08 FAIL blocks CG_Q, CG_L, CG_ALL. Secondary (not preregistered as primary): pair-sign retention improved robustly (CIs above 0) — the objective preserves decision signs without reducing the size of the differential error. Atlas results E03/E04/E12/E14/E15 (all PASS, Q and L) remain reportable. E09 may still run as a descriptive cost check; it cannot rescue CG.
