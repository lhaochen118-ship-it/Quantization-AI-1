"""W0-04 B00 — KCQ Kernel-Contract Schema & Adversarial Test Vectors (gate B-G0, executable contract spec).

CPU only. Backend-neutral: no native kernel is inspected or named; every backend-specific behaviour is a
schema field that may be "UNKNOWN" and is left for B01.

Usage: python3 jobs/B00/run.py [UTC_STAMP]
"""
import ast, hashlib, json, os, re, shutil, subprocess, sys, time
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import jsonschema  # noqa: E402
from qv02.evidence import run_dir, write_manifest, write_gate, sha256_file  # noqa: E402
import contract_schema as CS  # noqa: E402
import vectors as V  # noqa: E402

SRC = ["reference_arithmetic.py", "oracle_exact.py", "contract_schema.py", "vectors.py", "test_b00.py", "run.py"]
# Names of concrete native backends / libraries / kernel formats. B00 must not make claims about any of them.
BACKEND_TERMS = ["llama", "ggml", "gguf", "bitsandbytes", "bnb", "exllama", "marlin", "cutlass", "tensorrt", "awq",
                 "gptq", "cublas", "_int_mm", "triton", "vllm", "machete", "fbgemm", "onednn", "hqq", "q4_0", "q4_k",
                 "q8_0", "torchao", "autoround", "qlora"]
CFG = {"seed": V.SEED, "quotient_modes": V.O.QUOTIENT_MODES, "rules": V.O.RULES,
       "dequant_formulas": V.O.DEQUANT_FORMULAS, "scale_casts": V.O_SCALE_CASTS, "packings": list(V.PACKINGS),
       "tile_boundaries": [16, 32, 64, 128, 256], "odd_group_sizes": [1, 3, 5, 7, 33, 127, 129],
       "schema_dialect": "https://json-schema.org/draft/2020-12/schema", "backend_specific": False}
LOG = []


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def main():
    stamp = sys.argv[1] if len(sys.argv) > 1 else None
    d = run_dir("B00", stamp)
    t0 = time.time()
    T = {}
    write_manifest(d, "B00", [], CFG, {"source_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in SRC},
                                       "jsonschema_version": __import__("importlib.metadata").metadata.version("jsonschema")})
    log("run dir", d)

    # ---------------- TC-B00-01 schema + example
    schema = CS.build_schema()
    example = CS.build_example()
    json.dump(schema, open(os.path.join(d, "kernel_contract.schema.json"), "w"), indent=1)
    json.dump(example, open(os.path.join(d, "example_contract_affine_int4_g128.json"), "w"), indent=1)
    jsonschema.Draft202012Validator.check_schema(schema)
    ex_errs = [e.message for e in jsonschema.Draft202012Validator(schema).iter_errors(example)]
    n_fields = len(CS.schema_property_paths(schema))
    n_unknown_example = sum(1 for p in CS.leaf_paths(example) if _get(example, p) == "UNKNOWN")
    log("schema fields", n_fields, "example validation errors", ex_errs, "UNKNOWN in example", n_unknown_example)
    T["schema"] = round(time.time() - t0, 2)

    # ---------------- vectors: generate, save, regenerate twice (in-process + fresh process) and compare
    t1 = time.time()
    A, index = V.generate()
    pre = os.path.join(d, "adversarial_vectors")
    V.save_npz_deterministic(pre + ".npz", A)
    json.dump(index, open(pre + ".json", "w"), indent=1, sort_keys=True)
    h1 = (sha256_file(pre + ".npz"), sha256_file(pre + ".json"))
    regen = os.path.join(d, "_regen_tmp")
    os.makedirs(regen, exist_ok=True)
    A2, index2 = V.generate()
    V.save_npz_deterministic(os.path.join(regen, "inproc.npz"), A2)
    json.dump(index2, open(os.path.join(regen, "inproc.json"), "w"), indent=1, sort_keys=True)
    h2 = (sha256_file(os.path.join(regen, "inproc.npz")), sha256_file(os.path.join(regen, "inproc.json")))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="12345")
    subprocess.run([sys.executable, os.path.join(HERE, "vectors.py"), os.path.join(regen, "subproc")], check=True,
                   env=env, cwd=regen)
    h3 = (sha256_file(os.path.join(regen, "subproc.npz")), sha256_file(os.path.join(regen, "subproc.json")))
    # the subprocess writes compact JSON; compare canonical JSON content for the index
    j3 = json.load(open(os.path.join(regen, "subproc.json")))
    idx_same = json.dumps(j3, sort_keys=True) == json.dumps(index, sort_keys=True) == json.dumps(index2, sort_keys=True)
    shutil.rmtree(regen)
    det = {"npz_sha256_run": h1[0], "npz_sha256_inprocess_regen": h2[0], "npz_sha256_subprocess_regen": h3[0],
           "index_sha256_run": h1[1], "index_sha256_inprocess_regen": h2[1], "index_content_identical": idx_same,
           "npz_bytes_identical": h1[0] == h2[0] == h3[0]}
    log("determinism", det)
    T["vectors"] = round(time.time() - t1, 2)

    # ---------------- copy implementation
    shutil.copy(os.path.join(HERE, "reference_arithmetic.py"), os.path.join(d, "reference_arithmetic.py"))
    os.makedirs(os.path.join(d, "src"), exist_ok=True)
    for f in SRC:
        shutil.copy(os.path.join(HERE, f), os.path.join(d, "src", f))

    # ---------------- tests against the saved artifacts
    t2 = time.time()
    junit = os.path.join(d, "test_junit.xml")
    env_t = dict(env, B00_VECTORS=pre)
    p = subprocess.run([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", "--junitxml", junit,
                        os.path.join(HERE, "test_b00.py")], capture_output=True, text=True, env=env_t, cwd=d)
    open(os.path.join(d, "test_log.txt"), "w").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    tests = _parse_junit(junit)
    log("pytest exit", p.returncode, "summary", {k: v for k, v in tests.items() if k != "cases"})
    T["tests"] = round(time.time() - t2, 2)

    # ---------------- static checks: oracle independence, no backend-specific claims
    def imports(f):
        tree = ast.parse(open(os.path.join(HERE, f)).read())
        out = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                out |= {a.name.split(".")[0] for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                out.add((n.module or "").split(".")[0])
        return out
    oracle_imports = imports("oracle_exact.py")
    gen_imports = imports("vectors.py")
    oracle_indep = oracle_imports <= {"math", "fractions"}
    gen_indep = "reference_arithmetic" not in gen_imports
    log("oracle imports", sorted(oracle_imports), "generator imports", sorted(gen_imports))
    scan_files = ["kernel_contract.schema.json", "example_contract_affine_int4_g128.json", "adversarial_vectors.json",
                  "reference_arithmetic.py"] + [os.path.join("src", f) for f in SRC if f != "run.py"]
    hits = {}
    for f in scan_files:
        txt = open(os.path.join(d, f)).read().lower()
        h = [t for t in BACKEND_TERMS if re.search(r"(?<![a-z])" + re.escape(t), txt)]
        if h:
            hits[f] = h

    # ---------------- counts
    sets = {c["set"]: c for c in index["case_sets"]}
    per_tc = {}
    for c in index["case_sets"]:
        e = per_tc.setdefault(c["tc"], {"vectors": 0, "expected_outcomes": 0, "sets": {}})
        e["vectors"] += c["n_vectors"]
        e["expected_outcomes"] += c["n_expected_outcomes"]
        e["sets"][c["set"]] = c["n_vectors"]
    per_tc["TC-B00-01"] = {"schema_property_paths": n_fields, "example_unknown_fields": n_unknown_example}
    tc_tests = {tc: [n for n in tests["cases"] if n.startswith(f"test_tc0{tc[-1]}")] for tc in
                ("TC-B00-01", "TC-B00-02", "TC-B00-03", "TC-B00-04")}
    tc_ok = {tc: bool(v) and all(tests["cases"][n] == "passed" for n in v) for tc, v in tc_tests.items()}
    other_ok = all(v == "passed" for n, v in tests["cases"].items())
    findings = {
        "R_vectors_where_quotient_mode_changes_code_vs_EXACT": {m: sets["R"]["summary"][
            "vectors_where_mode_differs_from_EXACT"][m]["RNE"] for m in V.O.QUOTIENT_MODES},
        "R_vectors_where_FLOOR_ADD_HALF_FP32_differs_from_RNE": sets["R"]["summary"][
            "vectors_where_rule_differs_from_RNE_exact_mode"]["FLOOR_ADD_HALF_FP32"],
        "DQ_classification_counts": sets["DQ"]["classification_counts"],
        "AC_classes": {m["case"]: m["classification"] for m in sets["AC"]["cases"]},
        "XS_mode_dependent": sum(c.startswith("MODE_DEPENDENT") for c in sets["XS"]["classification"]),
    }

    crit = [
        {"id": "TC-B00-01", "desc": "kernel_contract.schema.json is valid JSON Schema 2020-12; example instance "
                                    "validates; every section and leaf accepts \"UNKNOWN\"; invalid instances are "
                                    "rejected; all required concepts present (tests test_tc01_*)",
         "passed": (not ex_errs) and tc_ok["TC-B00-01"]},
        {"id": "TC-B00-02", "desc": "rounding tie / +-1ulp / straddle vectors (fp16, fp32, several scales, 10 rules, "
                                    "5 quotient modes, stochastic, codebook ties) with Fraction-computed expected "
                                    "codes; reference matches all (tests test_tc02_*)",
         "passed": tc_ok["TC-B00-02"] and oracle_indep and gen_indep},
        {"id": "TC-B00-03", "desc": "range/overflow vectors (clamp, wrap, zero/negative/NaN/Inf scale+input policies, "
                                    "subnormal/huge scales, scale casts, scale computation, dequant order, int32/int16 "
                                    "accumulator overflow with long K) each with expected result + classification; "
                                    "reference matches (tests test_tc03_*)",
         "passed": tc_ok["TC-B00-03"]},
        {"id": "TC-B00-04", "desc": "pack/unpack round trip exact for 10 packings incl. LSB/MSB nibble order, 32-bit "
                                    "interleave permutations (LE/BE), 3-bit bitstreams; tile-boundary shapes 15..257; "
                                    "odd groups; invalid layouts raise the specified error (tests test_tc04_*)",
         "passed": tc_ok["TC-B00-04"]},
        {"id": "DETERMINISM", "desc": "adversarial_vectors.npz regenerates byte-identically (in-process and fresh "
                                      "process) and the JSON index is identical",
         "passed": det["npz_bytes_identical"] and idx_same and det["index_sha256_run"] == det["index_sha256_inprocess_regen"]},
        {"id": "ALL_TESTS", "desc": "every reference test passes (no failures, errors or skips)",
         "passed": tests["failures"] == 0 and tests["errors"] == 0 and tests["skipped"] == 0 and tests["tests"] > 0
         and other_ok},
        {"id": "NO_BACKEND_CLAIM", "desc": "no concrete backend/library/kernel-format name appears in the contract "
                                           "artifacts, vector index or code",
         "passed": not hits},
        {"id": "ORACLE_INDEPENDENT", "desc": "expected values come from oracle_exact.py (Fraction/int only, no numpy, "
                                             "does not import reference_arithmetic); generator never imports the "
                                             "reference", "passed": oracle_indep and gen_indep},
    ]
    status = "PASS" if all(c["passed"] for c in crit) else "FAIL"
    T["total"] = round(time.time() - t0, 2)
    measured = {"per_test_case": per_tc, "tests": {k: v for k, v in tests.items()}, "determinism": det,
                "backend_term_hits": hits, "example_validation_errors": ex_errs, "findings": findings, "timing_s": T}
    md = _gate_md(status, crit, per_tc, tests, det, findings, d, T)
    open(os.path.join(d, "B00_GATE.md"), "w").write(md)
    open(os.path.join(d, "report.md"), "w").write(md)
    open(os.path.join(d, "run_log.txt"), "w").write("\n".join(LOG) + "\n")
    arts = ["kernel_contract.schema.json", "example_contract_affine_int4_g128.json", "adversarial_vectors.npz",
            "adversarial_vectors.json", "reference_arithmetic.py", "test_log.txt", "test_junit.xml", "B00_GATE.md",
            "report.md", "run_log.txt", "job_manifest.json"] + [os.path.join("src", f) for f in SRC]
    write_gate(d, "B00", "B-G0 — executable contract specification", status, crit, measured,
               "Backend-neutral contract schema plus deterministic adversarial vectors whose expectations are computed "
               "with exact rational arithmetic independently of the vectorised reference; PASS only if every "
               "criterion holds. No native kernel was inspected (that is B01/B02).", arts)
    log("GATE", status)
    return status


def _get(o, p):
    for k in p:
        o = o[k]
    return o


def _parse_junit(path):
    r = ET.parse(path).getroot()
    ts = r if r.tag == "testsuite" else r.find("testsuite")
    cases = {}
    for tc in ts.iter("testcase"):
        st = "passed"
        for k in ("failure", "error", "skipped"):
            if tc.find(k) is not None:
                st = k
        cases[tc.get("name")] = st
    return {"tests": int(ts.get("tests")), "failures": int(ts.get("failures")), "errors": int(ts.get("errors")),
            "skipped": int(ts.get("skipped")), "time_s": float(ts.get("time")), "cases": cases}


def _gate_md(status, crit, per_tc, tests, det, F, d, T):
    L = [f"# B00 — KCQ Kernel-Contract Schema & Adversarial Test Vectors — gate B-G0: **{status}**", "",
         f"Run dir: `{os.path.relpath(d, ROOT)}` · job W0-04 · wave 0 · CPU only · {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
         "", "## Question",
         "Which numerical and layout semantics must a quantizer reproduce to be bit-faithful to a quantized kernel, "
         "and which deterministic adversarial vectors expose a mismatch? This job is deliberately backend-neutral: "
         "it defines the vocabulary and the vectors *before* any native backend is inspected (B01) or run (B02).",
         "", "## Criteria", "", "| id | passed | criterion |", "|---|---|---|"]
    L += [f"| {c['id']} | {'yes' if c['passed'] else 'NO'} | {c['desc']} |" for c in crit]
    L += ["", "## Artifacts",
          "- `kernel_contract.schema.json` — JSON Schema draft 2020-12; every leaf and every section accepts the "
          "literal `\"UNKNOWN\"`; per-field provenance map (`/json/pointer` -> {kind: SOURCE_CODE|DIRECT_TEST|"
          "SPEC_DOCUMENT|INFERRED|ASSUMED|NONE, ref}) for B01.",
          "- `example_contract_affine_int4_g128.json` — generic affine uint4, g=128 along K, fp16 scale, int zero-point; "
          f"format-level facts filled, implementation-level facts UNKNOWN ({per_tc['TC-B00-01']['example_unknown_fields']} "
          "UNKNOWN fields/sections). Validated with `jsonschema` Draft202012Validator.",
          "- `adversarial_vectors.npz` + `adversarial_vectors.json` (index: per set: arrays, axes, semantics, per-vector "
          "labels, expected outcomes, classification). int64 sentinel `-2^63` marks an expected raise.",
          "- `reference_arithmetic.py` (vectorised numpy implementation under test); `src/` holds the oracle, "
          "schema builder, generator, tests and runner as executed.",
          "- `test_log.txt`, `test_junit.xml`, `run_log.txt`, `job_manifest.json`, `gate_evidence.json`.",
          "", "## Vector counts", "", "| test case | sets (vectors) | vectors | expected outcomes |", "|---|---|---|---|"]
    for tc in ("TC-B00-02", "TC-B00-03", "TC-B00-04"):
        e = per_tc[tc]
        L.append(f"| {tc} | {', '.join(f'{k} ({v})' for k, v in e['sets'].items())} | {e['vectors']} | "
                 f"{e['expected_outcomes']} |")
    L += [f"| TC-B00-01 | schema property paths: {per_tc['TC-B00-01']['schema_property_paths']} | — | — |", "",
          f"Tests: {tests['tests']} run, {tests['failures']} failures, {tests['errors']} errors, {tests['skipped']} "
          f"skipped ({tests['time_s']:.1f} s).", "",
          "Set legend: R rounding ties/near-ties; SR stochastic floor(v+u); CB nearest-codebook ties; CL clamp/"
          "saturate/wrap; PO zero/negative/NaN/Inf policies; XS subnormal/huge scales x quotient modes; SC scale "
          "dtype casts (fp16, bf16, e4m3fn sat/nan, e5m2, e8m0 floor/ceil); SCC scale/zero computation; DQ dequant "
          "order of operations; AC accumulator overflow; PK pack/unpack round trips; LI invalid layouts.",
          "", "## Determinism",
          f"npz sha256 (run / in-process regen / fresh-process regen): `{det['npz_sha256_run'][:16]}…` / "
          f"`{det['npz_sha256_inprocess_regen'][:16]}…` / `{det['npz_sha256_subprocess_regen'][:16]}…` — identical: "
          f"{det['npz_bytes_identical']}; index JSON content identical: {det['index_content_identical']}. The npz is "
          "written with fixed zip timestamps and sorted members; inputs come from fixed lists and numpy PCG64 streams "
          f"with seed {V.SEED}.",
          "", "## Observations the vectors already expose (backend-independent arithmetic facts)",
          f"- Quotient computation changes the RNE code on the R set: {F['R_vectors_where_quotient_mode_changes_code_vs_EXACT']} "
          "vectors (of the R set) versus exact x/s. A near-tie x = tie ± 1 ulp can collapse onto the tie after fp32 "
          "division or reciprocal multiply, and fp16 evaluation collapses many more. A fake-quant evaluation in "
          "exact/fp64 arithmetic can therefore disagree with a kernel-side quantizer on boundary codes.",
          f"- The float idiom floor(fl32(v + 0.5)) differs from exact round-half-up / RNE on "
          f"{F['R_vectors_where_FLOOR_ADD_HALF_FP32_differs_from_RNE']} R vectors (double rounding just below 0.5 and ties).",
          f"- Dequant order of operations in fp16 (all q, z in [0,15] x 6 scales): {F['DQ_classification_counts']}.",
          f"- Accumulator: {F['AC_classes']}. Transient overflow cases show that two's-complement wrap returns the exact "
          "sum while per-step saturation does not; signed overflow is UB in C/C++, so a contract must state it.",
          f"- Subnormal/huge scales: {F['XS_mode_dependent']} XS vectors whose code depends on the quotient mode "
          "(e.g. fl(1/s) overflowing to inf).",
          "", "## Method",
          "Expected values are produced by `oracle_exact.py` using only `fractions.Fraction` and Python integers "
          "(correctly rounded binary-format conversion implemented from first principles, cross-checked in the tests "
          "against IEEE fp64->fp32 and fp32->fp16 casts on 6000 random values). `reference_arithmetic.py` is a "
          "separate vectorised numpy implementation (frexp/rint/ldexp format rounding, floor/fraction half-rules, "
          "cumsum-based saturating accumulation, packbits / shifted-word packing). Tests compare them bit-for-bit "
          "on the *saved* npz.",
          "", "## Limitations (honest)",
          "- No native backend was inspected, built or executed; every backend-specific property is a schema field "
          "(UNKNOWN in the example). Whether any real kernel uses a given rule/mode/order is for B01 to establish "
          "from source and direct tests, and for B02 to check against these vectors.",
          "- The vectors are adversarial, not exhaustive: rounding vectors use 7 scales x 9 tie points x 4 integer "
          "points per dtype; tile boundaries are probed for K in {15..257} with N fixed, N in {15..129} with K=40.",
          "- Hardware-specific arithmetic is not modelled: approximate fp16 division/reciprocal instructions, "
          "flush-to-zero/denormals-are-zero modes, fused tensor-core accumulation order, non-sequential (tree/split-K) "
          "float reductions and fp16/fp32 accumulation rounding are representable in the schema "
          "(reduction_order, partial_sum_dtype, fused_multiply_add) but have no vectors yet; the accumulator vectors "
          "cover integer accumulation only.",
          "- EXACT-mode exactness of the reference relies on a stated float64 side-preservation argument valid for "
          "|x/s| < 2^28 with fp16/fp32 operands; vectors stay in that domain (larger quotients only affect clamped "
          "results). Stochastic rounding is specified only for float-valued quotient modes with explicit u.",
          "- The codebook set uses a synthetic normal-quantile table rounded to fp16, not any official table.",
          "- Packing covers 1-D-along-K containers/bitstreams with intra-container permutations; tile-level "
          "(multi-row) shuffles and self-contained block structs (scale embedded with codes) are expressible in the "
          "schema (`permutation_scope`, `metadata_layout.block_struct`) but not yet executed by the reference.",
          "- NaN/zero-scale behaviour is specified as explicit policies (RAISE / GUARD_ZERO_CODE / IEEE x SATURATE); "
          "native behaviour for these classes is UNKNOWN and frequently undefined.",
          "", "## Decision",
          f"Gate B-G0: **{status}**. " + ("Contract schema and deterministic adversarial vectors are ready; no "
                                         "backend-specific claim is made. B01 may instantiate the schema for a "
                                         "concrete backend; B02 can run these vectors." if status == "PASS" else
                                         "See failing criteria above; B01/B02 must not consume these artifacts."),
          "", f"Timing (s): {T}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    st = main()
    sys.exit(0)
