"""B00 reference tests: reference_arithmetic must reproduce the independently computed expectations.

Vectors are read from $B00_VECTORS (path prefix of adversarial_vectors.{npz,json}); if unset they are
generated in a temporary directory.
"""
import copy, json, math, os, sys, tempfile
from fractions import Fraction as Fr
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import contract_schema as CS  # noqa: E402
import oracle_exact as O  # noqa: E402
import reference_arithmetic as R  # noqa: E402
import vectors as V  # noqa: E402

jsonschema = pytest.importorskip("jsonschema")


@pytest.fixture(scope="session")
def vec():
    pre = os.environ.get("B00_VECTORS")
    if not pre:
        d = tempfile.mkdtemp()
        pre = os.path.join(d, "adversarial_vectors")
        A, index = V.generate()
        V.save_npz_deterministic(pre + ".npz", A)
        json.dump(index, open(pre + ".json", "w"))
    A = dict(np.load(pre + ".npz", allow_pickle=False))
    index = json.load(open(pre + ".json"))
    sets = {c["set"]: c for c in index["case_sets"]}
    return A, index, sets


SENT = V.SENT


# ====================================================================== TC-B00-01 schema
@pytest.fixture(scope="session")
def schema():
    return CS.build_schema()


def _validator(schema):
    return jsonschema.Draft202012Validator(schema)


def test_tc01_schema_is_valid_draft_2020_12(schema):
    jsonschema.Draft202012Validator.check_schema(schema)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"


def test_tc01_example_validates(schema):
    errs = list(_validator(schema).iter_errors(CS.build_example()))
    assert not errs, [e.message for e in errs]


def test_tc01_every_field_accepts_UNKNOWN(schema):
    v = _validator(schema)
    ex = CS.build_example()
    paths = CS.schema_property_paths(schema)
    assert len(paths) > 100
    allu = CS.full_instance_with_all_unknown(schema)
    assert not list(v.iter_errors(allu)), "instance with every leaf UNKNOWN must validate"
    for p in paths:
        # probe each leaf inside the concrete example section when it exists (else in the all-UNKNOWN instance)
        base = ex if (len(p) == 1 or isinstance(ex.get(p[0]), dict)) else allu
        inst = CS.set_path(base, p, "UNKNOWN")
        errs = list(v.iter_errors(inst))
        assert not errs, (p, [e.message for e in errs])


def test_tc01_invalid_instances_rejected(schema):
    v = _validator(schema)
    ex = CS.build_example()
    bad = [CS.set_path(ex, ("weight_code", "bits"), 5.5), CS.set_path(ex, ("weight_code", "bits"), 17),
           CS.set_path(ex, ("code_rounding", "rule"), "RNEE"), CS.set_path(ex, ("packing",), {"mode": "CONTAINER"}),
           CS.set_path(ex, ("grouping", "group_axis"), "M"), CS.set_path(ex, ("weight_code", "unknown_field"), 1),
           CS.set_path(ex, ("provenance",), {"no_slash": {"kind": "SOURCE_CODE", "ref": "x"}}),
           CS.set_path(ex, ("provenance",), {"/x": {"kind": "GUESS", "ref": "x"}}),
           CS.set_path(ex, ("accumulation", "overflow"), "unknown"),     # lower-case is not the UNKNOWN literal
           {k: val for k, val in ex.items() if k != "dequant"}]
    for b in bad:
        assert list(v.iter_errors(b)), b


REQUIRED_CONCEPTS = {
    "code format bits": ("weight_code", "bits"), "signedness": ("weight_code", "signedness"),
    "codebook": ("weight_code", "codebook"), "affine/symmetric": ("weight_code", "value_kind"),
    "scale dtype": ("scale", "dtype"), "scale rounding": ("scale", "rounding_to_dtype"),
    "scale computation rule": ("scale", "computation"), "zero-point kind": ("zero_point", "kind"),
    "zero-point dtype": ("zero_point", "dtype"), "dequant formula": ("dequant", "formula"),
    "dequant order": ("dequant", "operation_order"), "fma": ("dequant", "fused_multiply_add"),
    "activation quantization": ("activation_quantization", "enabled"),
    "accumulator dtype": ("accumulation", "accumulator_dtype"), "accumulator width": ("accumulation", "accumulator_bits"),
    "overflow": ("accumulation", "overflow"), "code clamp": ("code_clamp", "behaviour"),
    "code rounding": ("code_rounding", "rule"), "output cast": ("epilogue", "output_cast_rounding"),
    "epilogue order": ("epilogue", "steps"), "bit order": ("packing", "bit_order"),
    "nibble order/endianness": ("packing", "endianness"), "interleave": ("packing", "permutation"),
    "group size": ("grouping", "group_size"), "group axis": ("grouping", "group_axis"),
    "padding": ("padding", "rule"), "tiles": ("tiling", "tile_k"), "alignment": ("alignment", "base_pointer_bytes"),
    "metadata layout": ("metadata_layout", "scale_order"), "zero scale": ("scale", "zero_scale_policy"),
    "nonfinite": ("nonfinite_policy", "nan_weight"),
}


def test_tc01_schema_covers_required_concepts(schema):
    paths = set(CS.schema_property_paths(schema))
    missing = [c for c, p in REQUIRED_CONCEPTS.items() if p not in paths]
    assert not missing, missing


# ====================================================================== oracle self-checks
def test_oracle_hand_values():
    h = Fr(1, 2)
    assert O.round_rule(Fr(5, 2), "RNE") == 2 and O.round_rule(Fr(7, 2), "RNE") == 4
    assert O.round_rule(-Fr(5, 2), "HALF_AWAY_FROM_ZERO") == -3
    assert O.round_rule(-Fr(5, 2), "HALF_UP") == -2 and O.round_rule(Fr(5, 2), "HALF_DOWN") == 2
    assert O.round_rule(-Fr(5, 2), "HALF_TOWARD_ZERO") == -2 and O.round_rule(-h, "FLOOR") == -1
    assert O.round_rule(h - Fr(1, 2 ** 25), "FLOOR_ADD_HALF_FP32") == 1       # classic floor(x+0.5) double rounding
    assert O.round_rule(h - Fr(1, 2 ** 25), "HALF_UP") == 0
    assert O.round_to_format(Fr(65520), "fp16") == float("inf")
    assert O.round_to_format(Fr(65519), "fp16") == 65504
    assert O.round_to_format(Fr(1, 2 ** 25), "fp16") == 0                      # tie with 0 -> even (0)
    assert O.round_to_format(Fr(464), "e4m3fn") == 448 and O.round_to_format(Fr(465), "e4m3fn") == 448
    assert O.round_to_format(Fr(465), "e4m3fn", "NAN") != O.round_to_format(Fr(465), "e4m3fn", "NAN")


def test_oracle_matches_ieee_casts_on_random_values():
    """Cross-validate the Fraction rounding against IEEE hardware casts (fp64->fp32, fp32->fp16)."""
    rng = np.random.default_rng(1)
    x = (rng.standard_normal(3000) * np.exp2(rng.uniform(-30, 20, 3000))).astype(np.float64)
    for v in x:
        assert float(O.round_to_format(Fr(float(v)), "fp32")) == float(np.float32(v))
    x32 = (rng.standard_normal(3000) * np.exp2(rng.uniform(-28, 17, 3000))).astype(np.float32)
    with np.errstate(over="ignore"):
        for v in x32:
            assert O.to_float(O.round_to_format(Fr(float(v)), "fp16")) == float(np.float16(v))


# ====================================================================== TC-B00-02 rounding
def _ops(A, i):
    dt = np.float16 if A["R__is_fp16"][i] else np.float32
    return dt


def test_tc02_rounding_boundaries(vec):
    A, _, S = vec
    exp = A["R__expected_code"]
    x, s, f16 = A["R__x_fp64"], A["R__s_fp64"], A["R__is_fp16"]
    checked = 0
    for dt, sel in ((np.float16, f16), (np.float32, ~f16)):
        xi, si = x[sel].astype(dt), s[sel].astype(dt)
        assert np.array_equal(xi.astype(np.float64), x[sel]), "stored values must be exact in their dtype"
        for a, mode in enumerate(R.QUOTIENT_MODES):
            e = exp[sel][:, a, :]
            if np.any(e == SENT):
                for j in range(xi.size):
                    if e[j, 0] == SENT:
                        with pytest.raises(R.QuantError):
                            R.compute_quotient(xi[j:j + 1], si[j:j + 1], mode)
                ok = e[:, 0] != SENT
            else:
                ok = np.ones(xi.size, bool)
            v = R.compute_quotient(xi[ok], si[ok], mode)
            for b, rule in enumerate(R.RULES):
                got = R.round_codes(v, rule).astype(np.int64)
                bad = np.flatnonzero(got != e[ok, b])
                assert bad.size == 0, (mode, rule, [S["R"]["labels"][k] for k in np.flatnonzero(sel)[ok][bad][:5]])
                checked += got.size
            # full pipeline (unclamped range, z = 0) for RNE
            q = R.quantize(xi[ok], si[ok], 0, -2 ** 30, 2 ** 30, rule="RNE", mode=mode)
            assert np.array_equal(q, e[ok, 0])
    assert checked == int(np.sum(exp != SENT))


def test_tc02_tie_coverage(vec):
    _, _, S = vec
    labs = S["R"]["labels"]
    dts = S["R"]["operand_dtype"]
    for fmt in ("fp16", "fp32"):
        L = [l for l, d in zip(labs, dts) if d == fmt]
        for kind in ("TIE_EXACT", "BELOW_TIE_1ULP", "ABOVE_TIE_1ULP", "INT_EXACT", "BELOW_INT_1ULP", "ABOVE_INT_1ULP",
                     "STRADDLE_BELOW_TIE", "STRADDLE_ABOVE_TIE"):
            assert any(l.startswith(kind) for l in L), (fmt, kind)
        assert any(l.startswith("TIE_EXACT(k=-") for l in L) and any(l.startswith("TIE_EXACT(k=1") for l in L)
    # every rounding rule is distinguished from RNE by at least one vector, and vice versa
    summ = S["R"]["summary"]["vectors_where_rule_differs_from_RNE_exact_mode"]
    assert all(v > 0 for r, v in summ.items() if r != "RNE")


def test_tc02_stochastic(vec):
    A, _, S = vec
    exp = A["SR__expected_code"]
    for a, mode in enumerate(S["SR"]["axes"]["mode"]):
        for b, u in enumerate(A["SR__u"]):
            q = R.quantize(A["SR__x_fp32"], A["SR__s_fp32"], 0, -2 ** 30, 2 ** 30, mode=mode, u=float(u))
            assert np.array_equal(q, exp[:, a, b]), (mode, u)


def test_tc02_codebook(vec):
    A, _, S = vec
    v = A["CB__x_fp32"].astype(np.float64) / A["CB__s_fp32"].astype(np.float64)   # power-of-2 scales: exact
    for b, t in enumerate(S["CB"]["axes"]["tie_rule"]):
        got = R.nearest_codebook(v, A["CB__codebook_fp16"].astype(np.float64), t)
        assert np.array_equal(got, A["CB__expected_index"][:, b]), t
    assert any(l.startswith("MIDPOINT_TIE") for l in S["CB"]["labels"])


# ====================================================================== TC-B00-03 range / overflow
def test_tc03_clamp(vec):
    A, _, S = vec
    for a, rule in enumerate(S["CL"]["axes"]["rule"]):
        for b, cl in enumerate(S["CL"]["axes"]["clamp"]):
            for i in range(A["CL__x_fp32"].size):
                q = R.quantize(A["CL__x_fp32"][i:i + 1], A["CL__s_fp32"][i:i + 1], A["CL__z"][i], A["CL__qmin"][i],
                               A["CL__qmax"][i], rule=rule, clamp=cl)
                assert q[0] == A["CL__expected_code"][i, a, b], (i, rule, cl, S["CL"]["labels"][i])
    cls = S["CL"]["classification"]
    assert {"SATURATED_HIGH", "SATURATED_LOW", "BOUNDARY_EXACT", "IN_RANGE"} <= set(cls)


def test_tc03_policies_zero_scale_nan_inf(vec):
    A, _, S = vec
    outc = S["PO"]["expected_outcome"]
    n_raise = 0
    for j, (zs, nf) in enumerate(S["PO"]["axes"]["policy(zero_scale, nonfinite)"]):
        for i in range(A["PO__x_fp32"].size):
            args = (A["PO__x_fp32"][i:i + 1], A["PO__s_fp32"][i:i + 1], A["PO__z"][i], A["PO__qmin"][i], A["PO__qmax"][i])
            if outc[i][j].startswith("RAISE:"):
                with pytest.raises(R.QuantError) as ei:
                    R.quantize(*args, zero_scale=zs, nonfinite=nf)
                assert ei.value.kind == outc[i][j][6:], (S["PO"]["labels"][i], zs, nf)
                n_raise += 1
            else:
                with np.errstate(all="ignore"):
                    q = R.quantize(*args, zero_scale=zs, nonfinite=nf)
                assert q[0] == A["PO__expected_code"][i, j], (S["PO"]["labels"][i], zs, nf)
    assert n_raise > 0


def test_tc03_extreme_scales(vec):
    A, _, S = vec
    outc = S["XS"]["expected_outcome"]
    for a, mode in enumerate(S["XS"]["axes"]["mode"]):
        for i in range(A["XS__x_fp32"].size):
            args = (A["XS__x_fp32"][i:i + 1], A["XS__s_fp32"][i:i + 1], 0, -8, 7)
            if outc[i][a].startswith("RAISE:"):
                with pytest.raises(R.QuantError) as ei:
                    R.quantize(*args, mode=mode, nonfinite="SATURATE")
                assert ei.value.kind == outc[i][a][6:]
            else:
                q = R.quantize(*args, mode=mode, nonfinite="SATURATE")
                assert q[0] == A["XS__expected_code"][i, a], (S["XS"]["labels"][i], mode)
    assert any(c.startswith("MODE_DEPENDENT") for c in S["XS"]["classification"])


def _same(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])


def test_tc03_scale_casts(vec):
    A, _, S = vec
    for j, t in enumerate(S["SC"]["axes"]["target"]):
        got = R.cast_scale(A["SC__value_fp32"], t)
        assert _same(got, A["SC__expected"][:, j]), (t, np.flatnonzero(~((got == A["SC__expected"][:, j]) |
                                                                          (np.isnan(got) & np.isnan(A["SC__expected"][:, j])))))
    flat = {c for row in S["SC"]["classification"] for c in row}
    assert {"OVERFLOW_TO_INF", "UNDERFLOW_TO_ZERO", "EXACT", "ROUNDED", "SATURATED", "NAN"} <= flat


def test_tc03_scale_compute(vec):
    A, _, S = vec
    for i in range(A["SCC__groups_fp32"].shape[0]):
        for j, r in enumerate(S["SCC"]["axes"]["rule"]):
            with np.errstate(all="ignore"):
                s, z = R.compute_scale(A["SCC__groups_fp32"][i], r)
            assert _same([s], [A["SCC__expected_scale_fp16"][i, j]]), (S["SCC"]["labels"][i], r)
            assert (-1 if z is None else z) == A["SCC__expected_zero"][i, j], (S["SCC"]["labels"][i], r)


def test_tc03_dequant_order(vec):
    A, _, S = vec
    for j, f in enumerate(S["DQ"]["axes"]["formula"]):
        got = R.dequant(A["DQ__q"], A["DQ__z"], A["DQ__s_fp16"], f)
        assert _same(got, A["DQ__expected"][:, j]), f
    assert S["DQ"]["classification_counts"].get("ORDER_SENSITIVE_ROUNDING", 0) > 0


def test_tc03_accumulator_overflow(vec):
    A, _, S = vec
    off = A["AC__case_offsets"]
    for c, meta in enumerate(S["AC"]["cases"]):
        sl = slice(off[c], off[c + 1])
        a = np.repeat(A["AC__run_a"][sl].astype(np.int16), A["AC__run_count"][sl])
        b = np.repeat(A["AC__run_b"][sl].astype(np.int16), A["AC__run_count"][sl])
        assert a.size == meta["K"]
        bits = int(A["AC__acc_bits"][c])
        e = A["AC__expected"][c]
        for k, mode in enumerate(("exact", "wrap", "saturate_per_step", "saturate_final")):
            assert R.int_dot(a, b, bits, mode) == e[k], (meta["case"], mode)
        if e[4] >= 0:   # first overflowing partial-sum index, checked on a window
            lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
            k0 = int(e[4])
            pre = int(np.sum(a[:k0].astype(np.int64) * b[:k0]))
            assert lo <= pre <= hi and not lo <= pre + int(a[k0]) * int(b[k0]) <= hi
    labs = {m["classification"] for m in S["AC"]["cases"]}
    assert {"NO_OVERFLOW", "OVERFLOW_POS", "OVERFLOW_NEG", "TRANSIENT_OVERFLOW"} <= labs


def test_tc03_every_case_classified(vec):
    _, _, S = vec
    for k in ("CL", "XS", "SC", "SCC", "DQ"):
        assert len(S[k]["classification"]) == S[k]["n_vectors"], k
    for k in ("PO",):
        assert len(S[k]["labels"]) == S[k]["n_vectors"] and len(S[k]["expected_outcome"]) == S[k]["n_vectors"]
    assert all("classification" in m for m in S["AC"]["cases"])


# ====================================================================== TC-B00-04 packing / layout
def test_tc04_pack_unpack_roundtrip(vec):
    A, _, S = vec
    n = 0
    for c in S["PK"]["cases"]:
        nm, spec, N, K = c["name"], c["spec"], c["N"], c["K"]
        codes = A[nm + "__codes"].astype(np.int64)
        packed = R.pack_matrix(codes, spec)
        assert packed.dtype == np.uint8 and np.array_equal(packed, A[nm + "__expected_packed"]), nm
        assert packed.shape[1] % spec["row_alignment_bytes"] == 0
        un = R.unpack_matrix(A[nm + "__expected_packed"], N, K, spec)
        assert np.array_equal(un, codes), nm
        full = R.unpack_matrix(packed, N, K, spec, keep_padding=True)
        assert full.shape[1] == c["K_padded"] and np.all(full[:, K:] == spec["pad_code"]), nm
        zeros = A.get(nm + "__zeros")
        R.validate_layout(packed, A[nm + "__scales_fp16"], N, K, spec, zeros=zeros)
        deq = R.dequant_matrix(codes, A[nm + "__scales_fp16"], spec["group_size"], zeros)
        assert np.array_equal(deq, A[nm + "__expected_dequant_fp32"]), nm
        n += 1
    assert n == S["PK"]["n_vectors"]
    for pn in ("PX_P1", "PX_P2", "PX_P10", "PX_P9"):
        assert np.unique(A[pn + "__expected_packed"].ravel()).size == 256, pn   # bijective byte map


def test_tc04_tile_and_group_coverage(vec):
    _, _, S = vec
    Ks = {c["K"] for c in S["PK"]["cases"] if c["name"].startswith("PT_")}
    for t in (16, 32, 64, 128, 256):
        assert {t - 1, t, t + 1} <= Ks or t == 16 and {15, 16, 17} <= Ks
    gs = {c["spec"]["group_size"] for c in S["PK"]["cases"]}
    assert {1, 3, 5, 7, 33, 127, 129} <= gs
    orders = {(c["spec"]["mode"], c["spec"]["bit_order"], tuple(c["spec"].get("perm") or ())) for c in S["PK"]["cases"]}
    assert len(orders) >= 5


def _placed(arr, misalign):
    buf = np.zeros(arr.nbytes + 64, np.uint8)
    off = (-buf.ctypes.data) % 16 + misalign
    view = buf[off:off + arr.nbytes].view(arr.dtype).reshape(arr.shape)
    view[...] = arr
    return view


ERR = {"PackedLengthError": R.PackedLengthError, "AlignmentError": R.AlignmentError,
       "ScaleCountError": R.ScaleCountError, "SpecError": R.SpecError, "ShapeError": R.ShapeError,
       "CodeRangeError": R.CodeRangeError, "DtypeError": R.DtypeError}


def test_tc04_invalid_layouts_detected(vec):
    A, _, S = vec
    n_raise = 0
    for c in S["LI"]["cases"]:
        g = lambda k: A[c[k]] if k in c else None  # noqa: E731
        spec, N, K = c["spec"], c["N"], c["K"]

        def run():
            if c["operation"] == "validate":
                return R.validate_layout(g("packed"), g("scales"), N, K, spec, zeros=g("zeros"))
            if c["operation"] == "validate_base16":
                return R.validate_layout(_placed(g("packed"), c["base_misalign_bytes"]), g("scales"), N, K, spec,
                                         base_alignment_bytes=16)
            if c["operation"] == "pack":
                return R.pack_matrix(g("codes"), spec)
            if c["operation"] == "unpack":
                return R.unpack_matrix(g("packed"), N, K, spec)
            raise AssertionError(c["operation"])
        if c["expected"] == "OK":
            run()
            continue
        cls = ERR[c["expected"].split(":")[1]]
        with pytest.raises(cls):
            run()
        n_raise += 1
    # the same buffer aligned must pass the base-alignment check
    base = next(c for c in S["LI"]["cases"] if c["name"] == "base_pointer_misaligned")
    R.validate_layout(_placed(A[base["packed"]], 0), A[base["scales"]], base["N"], base["K"], base["spec"],
                      base_alignment_bytes=16)
    assert n_raise >= 20


# ====================================================================== determinism
def test_generation_deterministic_in_process():
    import hashlib
    h = []
    for _ in range(2):
        A, index = V.generate()
        m = hashlib.sha256()
        for k in sorted(A):
            m.update(k.encode()); m.update(str(A[k].dtype).encode()); m.update(str(A[k].shape).encode())
            m.update(np.ascontiguousarray(A[k]).tobytes())
        m.update(json.dumps(index, sort_keys=True).encode())
        h.append(m.hexdigest())
    assert h[0] == h[1]
