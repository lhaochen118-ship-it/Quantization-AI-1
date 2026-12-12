# B00 — KCQ Kernel-Contract Schema & Adversarial Test Vectors — gate B-G0: **PASS**

Run dir: `runs/B00/20261212T144608Z` · job W0-04 · wave 0 · CPU only · 2026-12-12T14:46:16Z

## Question
Which numerical and layout semantics must a quantizer reproduce to be bit-faithful to a quantized kernel, and which deterministic adversarial vectors expose a mismatch? This job is deliberately backend-neutral: it defines the vocabulary and the vectors *before* any native backend is inspected (B01) or run (B02).

## Criteria

| id | passed | criterion |
|---|---|---|
| TC-B00-01 | yes | kernel_contract.schema.json is valid JSON Schema 2020-12; example instance validates; every section and leaf accepts "UNKNOWN"; invalid instances are rejected; all required concepts present (tests test_tc01_*) |
| TC-B00-02 | yes | rounding tie / +-1ulp / straddle vectors (fp16, fp32, several scales, 10 rules, 5 quotient modes, stochastic, codebook ties) with Fraction-computed expected codes; reference matches all (tests test_tc02_*) |
| TC-B00-03 | yes | range/overflow vectors (clamp, wrap, zero/negative/NaN/Inf scale+input policies, subnormal/huge scales, scale casts, scale computation, dequant order, int32/int16 accumulator overflow with long K) each with expected result + classification; reference matches (tests test_tc03_*) |
| TC-B00-04 | yes | pack/unpack round trip exact for 10 packings incl. LSB/MSB nibble order, 32-bit interleave permutations (LE/BE), 3-bit bitstreams; tile-boundary shapes 15..257; odd groups; invalid layouts raise the specified error (tests test_tc04_*) |
| DETERMINISM | yes | adversarial_vectors.npz regenerates byte-identically (in-process and fresh process) and the JSON index is identical |
| ALL_TESTS | yes | every reference test passes (no failures, errors or skips) |
| NO_BACKEND_CLAIM | yes | no concrete backend/library/kernel-format name appears in the contract artifacts, vector index or code |
| ORACLE_INDEPENDENT | yes | expected values come from oracle_exact.py (Fraction/int only, no numpy, does not import reference_arithmetic); generator never imports the reference |

## Artifacts
- `kernel_contract.schema.json` — JSON Schema draft 2020-12; every leaf and every section accepts the literal `"UNKNOWN"`; per-field provenance map (`/json/pointer` -> {kind: SOURCE_CODE|DIRECT_TEST|SPEC_DOCUMENT|INFERRED|ASSUMED|NONE, ref}) for B01.
- `example_contract_affine_int4_g128.json` — generic affine uint4, g=128 along K, fp16 scale, int zero-point; format-level facts filled, implementation-level facts UNKNOWN (63 UNKNOWN fields/sections). Validated with `jsonschema` Draft202012Validator.
- `adversarial_vectors.npz` + `adversarial_vectors.json` (index: per set: arrays, axes, semantics, per-vector labels, expected outcomes, classification). int64 sentinel `-2^63` marks an expected raise.
- `reference_arithmetic.py` (vectorised numpy implementation under test); `src/` holds the oracle, schema builder, generator, tests and runner as executed.
- `test_log.txt`, `test_junit.xml`, `run_log.txt`, `job_manifest.json`, `gate_evidence.json`.

## Vector counts

| test case | sets (vectors) | vectors | expected outcomes |
|---|---|---|---|
| TC-B00-02 | R (542), SR (135), CB (144) | 821 | 29692 |
| TC-B00-03 | CL (140), PO (24), XS (45), SC (61), SCC (17), DQ (1536), AC (15) | 1838 | 7957 |
| TC-B00-04 | PK (262), LI (24) | 286 | 810 |
| TC-B00-01 | schema property paths: 121 | — | — |

Tests: 23 run, 0 failures, 0 errors, 0 skipped (3.6 s).

Set legend: R rounding ties/near-ties; SR stochastic floor(v+u); CB nearest-codebook ties; CL clamp/saturate/wrap; PO zero/negative/NaN/Inf policies; XS subnormal/huge scales x quotient modes; SC scale dtype casts (fp16, bf16, e4m3fn sat/nan, e5m2, e8m0 floor/ceil); SCC scale/zero computation; DQ dequant order of operations; AC accumulator overflow; PK pack/unpack round trips; LI invalid layouts.

## Determinism
npz sha256 (run / in-process regen / fresh-process regen): `aef98c998c5899ea…` / `aef98c998c5899ea…` / `aef98c998c5899ea…` — identical: True; index JSON content identical: True. The npz is written with fixed zip timestamps and sorted members; inputs come from fixed lists and numpy PCG64 streams with seed 20261212.

## Observations the vectors already expose (backend-independent arithmetic facts)
- Quotient computation changes the RNE code on the R set: {'EXACT': 0, 'FP32_DIV': 16, 'FP32_MUL_RECIP': 16, 'FP16_DIV': 70, 'FP16_MUL_RECIP': 78} vectors (of the R set) versus exact x/s. A near-tie x = tie ± 1 ulp can collapse onto the tie after fp32 division or reciprocal multiply, and fp16 evaluation collapses many more. A fake-quant evaluation in exact/fp64 arithmetic can therefore disagree with a kernel-side quantizer on boundary codes.
- The float idiom floor(fl32(v + 0.5)) differs from exact round-half-up / RNE on 64 R vectors (double rounding just below 0.5 and ties).
- Dequant order of operations in fp16 (all q, z in [0,15] x 6 scales): {'ALL_OVERFLOW': 72, 'ORDER_INSENSITIVE': 899, 'ORDER_SENSITIVE_OVERFLOW': 120, 'ORDER_SENSITIVE_ROUNDING': 445}.
- Accumulator: {'int8xint8_at_limit': 'NO_OVERFLOW', 'int8xint8_overflow_pos_by_1': 'OVERFLOW_POS', 'int8xint8_neg_fits': 'NO_OVERFLOW', 'int8xint8_overflow_neg': 'OVERFLOW_NEG', 'int8xint8_transient': 'TRANSIENT_OVERFLOW', 'int8xint8_saturate_then_zero_then_neg': 'TRANSIENT_OVERFLOW', 'int8xint8_multi_saturation': 'TRANSIENT_OVERFLOW', 'int4xint4_at_limit': 'NO_OVERFLOW', 'int4xint4_overflow_pos': 'OVERFLOW_POS', 'int4xint8_overflow_pos': 'OVERFLOW_POS', 'int4xint8_overflow_neg': 'OVERFLOW_NEG', 'int4xint4_acc16_at_limit': 'NO_OVERFLOW', 'int4xint4_acc16_overflow': 'OVERFLOW_POS', 'int4xint4_acc16_transient': 'TRANSIENT_OVERFLOW', 'int8xint8_random_k4096': 'NO_OVERFLOW'}. Transient overflow cases show that two's-complement wrap returns the exact sum while per-step saturation does not; signed overflow is UB in C/C++, so a contract must state it.
- Subnormal/huge scales: 9 XS vectors whose code depends on the quotient mode (e.g. fl(1/s) overflowing to inf).

## Method
Expected values are produced by `oracle_exact.py` using only `fractions.Fraction` and Python integers (correctly rounded binary-format conversion implemented from first principles, cross-checked in the tests against IEEE fp64->fp32 and fp32->fp16 casts on 6000 random values). `reference_arithmetic.py` is a separate vectorised numpy implementation (frexp/rint/ldexp format rounding, floor/fraction half-rules, cumsum-based saturating accumulation, packbits / shifted-word packing). Tests compare them bit-for-bit on the *saved* npz.

## Limitations (honest)
- No native backend was inspected, built or executed; every backend-specific property is a schema field (UNKNOWN in the example). Whether any real kernel uses a given rule/mode/order is for B01 to establish from source and direct tests, and for B02 to check against these vectors.
- The vectors are adversarial, not exhaustive: rounding vectors use 7 scales x 9 tie points x 4 integer points per dtype; tile boundaries are probed for K in {15..257} with N fixed, N in {15..129} with K=40.
- Hardware-specific arithmetic is not modelled: approximate fp16 division/reciprocal instructions, flush-to-zero/denormals-are-zero modes, fused tensor-core accumulation order, non-sequential (tree/split-K) float reductions and fp16/fp32 accumulation rounding are representable in the schema (reduction_order, partial_sum_dtype, fused_multiply_add) but have no vectors yet; the accumulator vectors cover integer accumulation only.
- EXACT-mode exactness of the reference relies on a stated float64 side-preservation argument valid for |x/s| < 2^28 with fp16/fp32 operands; vectors stay in that domain (larger quotients only affect clamped results). Stochastic rounding is specified only for float-valued quotient modes with explicit u.
- The codebook set uses a synthetic normal-quantile table rounded to fp16, not any official table.
- Packing covers 1-D-along-K containers/bitstreams with intra-container permutations; tile-level (multi-row) shuffles and self-contained block structs (scale embedded with codes) are expressible in the schema (`permutation_scope`, `metadata_layout.block_struct`) but not yet executed by the reference.
- NaN/zero-scale behaviour is specified as explicit policies (RAISE / GUARD_ZERO_CODE / IEEE x SATURATE); native behaviour for these classes is UNKNOWN and frequently undefined.

## Decision
Gate B-G0: **PASS**. Contract schema and deterministic adversarial vectors are ready; no backend-specific claim is made. B01 may instantiate the schema for a concrete backend; B02 can run these vectors.

Timing (s): {'schema': 1.54, 'vectors': 2.37, 'tests': 3.97, 'total': 8.07}
