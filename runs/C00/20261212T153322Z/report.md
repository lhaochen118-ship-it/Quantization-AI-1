# C00 report — CQS formal bound derivation

**Question.** Can a compositional, input-local output-error certificate for a quantized pre-norm transformer (RMSNorm, RoPE causal GQA attention, SwiGLU, residuals) be derived with explicit domains, proven, and shown sound and non-vacuous on toy cases?

**Method.** Theory in `CQS_THEORY.md`, proofs in `proof_notes.md`, implementation `cqs_cert.py` (float64 torch), tests `toy_certificate_tests.py`. Random cases (>=2000 per component), adversarial projected-gradient searches over the input ball and over the quantized weights, out-of-domain probes, intent-to-treat accounting of NOT_CERTIFIED outcomes.

**Result.** Gate C-G0 = **FAIL**. Soundness: zero violations on every random and adversarial probe; the adversarial search attains err/bound close to 1 for the single-step lemmas (linear 1.000, rmsnorm 0.735, softmax_lemma 1.000, attention 1.000, swiglu 1.000, composed 0.527). Single components: medians linear 1.12, rmsnorm 2.12, softmax_lemma 2.05, attention 2.59, swiglu 1.23. Composed 2-block certificate on the pre-registered distribution: coverage 3.8% (oracle ceiling 78.2%, naive-constant certificate 0.0%), ITT median ratio inf, certified-only median 31.1 (p90 81.8). Failed criteria: ['C-G0-5']. Vacuity comes from the per-token NORM interface between sub-layers/blocks: worst-case directions through attention logits/softmax and the SwiGLU second-order term inflate the propagated radius until the RMSNorm denominator domain is left. This is a non-vacuity FAIL, not a soundness failure.

**Criteria.**
- C-G0-1: PASS — 0 violations in-domain (random + adversarial incl. supplementary), tol rel 1e-9 abs 1e-12
- C-G0-2: PASS — 100% of out-of-domain probes NOT_CERTIFIED
- C-G0-3: PASS — >=2000 random cases per component/block/composed (ITT), >=100 effective (>=2 evaluations) composed and >=50 per-component adversarial searches
- C-G0-4: PASS — median ratio < 1e2 for each single component
- C-G0-5: FAIL — median composed ratio < 1e3 (ITT: NOT_CERTIFIED = +inf; addendum_1)
- C-G0-6: PASS — all lemma IDs referenced by code are defined in proof_notes.md

**Artifacts.** results.json, raw_*.csv (per-case/per-token rows), raw_adversarial.csv (search log), raw_out_of_domain.csv, stdout.log, timing.json, C00_GATE.md, gate_evidence.json, job_manifest.json.

**Runtime.** 3123 s CPU wall.
