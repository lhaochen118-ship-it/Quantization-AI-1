# Quantization Research V0.4 — Three Independent Branches

- Branch A: CSGC-KV — static calibrated grid + selective causal V-code correction.
- Branch B: FQGQ — functional quotient geometry + finite-radius curvature control.
- Branch C: CCIPQ — counterfactual source-conditioned predictive information preservation.

Jobs: 21. Test cases: 84.
Wave counts: {0: 6, 1: 3, 2: 3, 3: 3, 4: 3, 5: 3}. Branch counts: {'A': 7, 'B': 7, 'C': 7}.
Same-wave dependencies: 0% by construction.
CPU-only screening precedes model-scale GPU work: 0.5B → 1.5B → 3B cross-family → 7B/8B.

Important: K05_Q is a genuine FAIL. CSGC-KV is a new preregistered hypothesis, not a relabelled AKV success. Historical K05 documents/results are excluded from new fitting and confirmation.

Package contents:
- Quantization_Research_Master_Plan_V0.4_Three_Branches.pdf
- V04_THREE_BRANCH_JOB_MATRIX.csv
- V04_THREE_BRANCH_TEST_CASES.csv
- V04_THREE_BRANCH_DAG.csv
- V04_THREE_BRANCH_PRIOR_ART_MATRIX.csv
- V04_AGENT_MASTER_PROMPT_THREE_BRANCHES.md
