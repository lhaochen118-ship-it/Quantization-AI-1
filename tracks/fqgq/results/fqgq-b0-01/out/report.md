# B0-01 — Functional-geometry prior-art and novelty audit (gate B-G0): **PASS — NARROWED GO** (coordinator review requested)
Full audit: `B0-01_audit.md` (copy of state/novelty/B0-01_audit.md; sha256 in gate_evidence.json).
- Not new (excluded): lattice/CVP/Babai view of GPTQ, E8/D4/Leech/spherical codebooks, Hadamard incoherence, Hessian
  rounding, Fisher sensitivity/allocation, output-aware / full-model-KL layer Hessian (= the FQGQ metric G; YAQA ICML 2026,
  OAC AAAI 2025, GuidedQuant ICML 2025), Fisher-low-direction error steering (RSAVQ NeurIPS 2025), input-nullspace
  projection (Q2N), Taylor remainder bounds per se.
- Remaining narrow gap: finite-radius curvature (trust-region) control inside integer code selection with a checkable
  local certificate, and value beyond a Kronecker (YAQA-style) metric. Added binding controls: Kron-G+CD (YAQA-style) and
  solver-capacity control (GPTQ+CD).
- Read depth: targeted (abstract + method/theory extraction for YAQA and RSAVQ; abstracts for the rest); WarpQuant not
  found as a paper; FAMPWQ venue and Kohli et al. PMLR entry unverified; repositories not cloned.
