# L04 — REQ oracle-to-learned-router gap test (gate L-REQ-1): **BLOCKED**

Spec: L01-SPEC-1.0 section L04 (sha256 `52464ee48792dcd7c9ecd0ad79008098ebf3df88daa93186c22a06e1976e3d06`). Preflight failed: P1 failed; P3 failed

## Criteria

- **V-Z03** PASS — Z03 G2 gate evidence present with status PASS
- **P1** FAIL — hooked fp16 MoE block output == module output (rel<=1e-3); routes identical except ties
- **P2** PASS — fp16 suffix NLL on 16 docs finite and P-fp16 holds
- **P3** FAIL — peak memory <= 14 GB per GPU
