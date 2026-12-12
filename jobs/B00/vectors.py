"""B00 deterministic adversarial vector generation.

Inputs are built from fixed lists and numpy PCG64 streams with fixed seeds; every EXPECTED value is
computed by oracle_exact (Fraction / Python-int arithmetic), never by reference_arithmetic.
Output: (arrays: name -> ndarray, index: JSON-serialisable description of every case set).
"""
import io, math, os, statistics, sys, zipfile
from fractions import Fraction as Fr
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle_exact as O  # noqa: E402

SEED = 20261212
SENT = np.iinfo(np.int64).min          # "expected outcome is a raise" sentinel in int64 expectation arrays
DT = {"fp16": np.float16, "fp32": np.float32}


def nxt(v, dt, up):
    return dt(np.nextafter(dt(v), dt(np.inf) if up else dt(-np.inf)))


def bracket(T, fmt):
    """Representability of exact Fraction T in fmt; returns (exact, nearest_below_or_equal, nearest_above)."""
    dt = DT[fmt]
    r = O.round_to_format(T, fmt)
    rv = dt(float(r))
    if r == T:
        return True, rv, rv
    if r < T:
        return False, rv, nxt(rv, dt, True)
    return False, nxt(rv, dt, False), rv


def fhex(v):
    return float(v).hex()


# ============================================================ TC-B00-02 rounding boundaries
def gen_rounding(A, idx):
    scales = [1.0, 0.5, 2.0 ** -10, 0.1, 3.0, 0.0137, 1.0 / 3.0]
    tie_ks = [-9, -8, -2, -1, 0, 1, 6, 7, 8]
    ints = [-8, -1, 1, 7]
    xs, ss, labels, dts = [], [], [], []
    for fmt in ("fp16", "fp32"):
        dt = DT[fmt]
        for s0 in scales:
            s = dt(s0)
            S = Fr(float(s))

            def add(x, lab):
                xs.append(float(x)); ss.append(float(s)); labels.append(lab); dts.append(fmt)
            for k in tie_ks:
                ex, lo, hi = bracket((k + Fr(1, 2)) * S, fmt)
                if ex:
                    add(lo, f"TIE_EXACT(k={k}+0.5)")
                    add(nxt(lo, dt, False), f"BELOW_TIE_1ULP(k={k}+0.5)")
                    add(nxt(lo, dt, True), f"ABOVE_TIE_1ULP(k={k}+0.5)")
                else:
                    add(lo, f"STRADDLE_BELOW_TIE(k={k}+0.5)")
                    add(hi, f"STRADDLE_ABOVE_TIE(k={k}+0.5)")
            for m in ints:
                ex, lo, hi = bracket(m * S, fmt)
                if ex:
                    add(lo, f"INT_EXACT(m={m})")
                    add(nxt(lo, dt, False), f"BELOW_INT_1ULP(m={m})")
                    add(nxt(lo, dt, True), f"ABOVE_INT_1ULP(m={m})")
                else:
                    add(lo, f"STRADDLE_BELOW_INT(m={m})")
                    add(hi, f"STRADDLE_ABOVE_INT(m={m})")
            add(dt(0.0), "ZERO")
            add(nxt(0.0, dt, True), "TINY_POS_SUBNORMAL")
            add(nxt(0.0, dt, False), "TINY_NEG_SUBNORMAL")
    n = len(xs)
    exp = np.zeros((n, len(O.QUOTIENT_MODES), len(O.RULES)), np.int64)
    raises = {}
    mode_sensitive = []
    for i in range(n):
        for a, mode in enumerate(O.QUOTIENT_MODES):
            try:
                v = O.quotient(xs[i], ss[i], mode)
                for b, rule in enumerate(O.RULES):
                    exp[i, a, b] = O.round_rule(v, rule)
            except O.OracleRaise as e:
                exp[i, a, :] = SENT
                raises[f"{i},{mode}"] = e.kind
        rne = exp[i, :, 0]
        mode_sensitive.append(bool(len(set(int(t) for t in rne if t != SENT)) > 1))
    A["R__x_fp64"] = np.array(xs, np.float64)
    A["R__s_fp64"] = np.array(ss, np.float64)
    A["R__is_fp16"] = np.array([d == "fp16" for d in dts], np.bool_)
    A["R__expected_code"] = exp
    rule_diff = {}
    for b, rule in enumerate(O.RULES):
        rule_diff[rule] = int(np.sum(exp[:, 0, b] != exp[:, 0, 0]))
    mode_diff = {m: {r: int(np.sum((exp[:, a, b] != exp[:, 0, b]) & (exp[:, a, b] != SENT)))
                     for b, r in enumerate(O.RULES)} for a, m in enumerate(O.QUOTIENT_MODES)}
    idx.append({"set": "R", "tc": "TC-B00-02", "title": "rounding boundary vectors (ties, +-1 ulp, straddles)",
                "n_vectors": n, "n_expected_outcomes": int(exp.size),
                "arrays": {"R__x_fp64": "input x (exact value of an fp16/fp32 number, stored as float64)",
                           "R__s_fp64": "scale s (exact fp16/fp32 value)", "R__is_fp16": "operand dtype is fp16",
                           "R__expected_code": f"int64 [n, mode, rule] unclamped integer code round(Q(x,s)), z=0; "
                                              f"{SENT} = expected raise (see raises)"},
                "axes": {"mode": O.QUOTIENT_MODES, "rule": O.RULES},
                "semantics": "q = rule(Q_mode(x, s)); EXACT = exact rational x/s; FP32_DIV = fl32(x/s); "
                             "FP32_MUL_RECIP = fl32(x*fl32(1/s)); FP16_* first cast x and s to fp16 (RNE). "
                             "FLOOR_ADD_HALF_FP32 = floor(fl32(fl32(v)+0.5)); RNE_MAGIC_FP32 = fl32(fl32(fl32(v)+M)-M).",
                "expected_by": "oracle_exact (fractions.Fraction)",
                "labels": labels, "operand_dtype": dts, "raises": raises,
                "mode_sensitive_rne": mode_sensitive,
                "classification_vocabulary": "label = position of x relative to the tie/integer grid of x/s; "
                                             "mode_sensitive_rne = RNE code depends on the quotient computation mode",
                "summary": {"vectors_where_rule_differs_from_RNE_exact_mode": rule_diff,
                            "vectors_where_mode_differs_from_EXACT": mode_diff}})


def gen_stochastic(A, idx, r_labels):
    us = [0.0, 2.0 ** -24, 0.25, 0.5 - 2.0 ** -24, 0.5, 0.5 + 2.0 ** -24, 0.75, 1.0 - 2.0 ** -24]
    x = A["R__x_fp64"]; s = A["R__s_fp64"]; f16 = A["R__is_fp16"]
    sel = [i for i in range(x.size) if not f16[i]][::2]       # fp32 operand subset
    modes = ["FP32_DIV", "FP16_DIV"]
    exp = np.zeros((len(sel), len(modes), len(us)), np.int64)
    for r, i in enumerate(sel):
        for a, m in enumerate(modes):
            v = O.quotient(float(x[i]), float(s[i]), m)
            for b, u in enumerate(us):
                exp[r, a, b] = O.stochastic_round(v, Fr(u))
    A["SR__x_fp32"] = x[sel].astype(np.float32)
    A["SR__s_fp32"] = s[sel].astype(np.float32)
    A["SR__u"] = np.array(us, np.float64)
    A["SR__expected_code"] = exp
    idx.append({"set": "SR", "tc": "TC-B00-02", "title": "stochastic rounding floor(v + u) with fixed u",
                "n_vectors": len(sel), "n_expected_outcomes": int(exp.size),
                "arrays": {"SR__x_fp32": "x", "SR__s_fp32": "s", "SR__u": "fixed dyadic u values",
                           "SR__expected_code": "int64 [n, mode, u] floor(Q_mode(x,s) + u)"},
                "axes": {"mode": modes, "u": us}, "expected_by": "oracle_exact",
                "labels": [r_labels[i] for i in sel],
                "classification_vocabulary": "label inherited from set R"})


def gen_codebook(A, idx):
    nd = statistics.NormalDist()
    raw = [nd.inv_cdf((i + 0.5) / 16) for i in range(16)]
    mx = max(abs(r) for r in raw)
    cb = sorted(set(float(np.float16(r / mx)) for r in raw))
    xs, ss, labels = [], [], []
    for s0 in (1.0, 0.5, 0.125):
        S = Fr(s0)
        for i in range(len(cb) - 1):
            mid = (Fr(cb[i]) + Fr(cb[i + 1])) / 2 * S
            ex, lo, hi = bracket(mid, "fp32")
            if ex:
                for v, lab in ((lo, "MIDPOINT_TIE"), (nxt(lo, np.float32, False), "BELOW_MID_1ULP"),
                               (nxt(lo, np.float32, True), "ABOVE_MID_1ULP")):
                    xs.append(float(v)); ss.append(s0); labels.append(f"{lab}(i={i})")
            else:
                for v, lab in ((lo, "STRADDLE_BELOW_MID"), (hi, "STRADDLE_ABOVE_MID")):
                    xs.append(float(v)); ss.append(s0); labels.append(f"{lab}(i={i})")
        for v, lab in ((cb[0] * s0 * 2, "BELOW_MIN"), (cb[-1] * s0 * 2, "ABOVE_MAX"), (0.0, "ZERO")):
            xs.append(float(np.float32(v))); ss.append(s0); labels.append(lab)
    ties = ["LOW_INDEX", "HIGH_INDEX", "EVEN_INDEX"]
    CB = [Fr(c) for c in cb]
    exp = np.array([[O.nearest_codebook(Fr(x) / Fr(s), CB, t) for t in ties] for x, s in zip(xs, ss)], np.int64)
    A["CB__codebook_fp16"] = np.array(cb, np.float16)
    A["CB__x_fp32"] = np.array(xs, np.float32)
    A["CB__s_fp32"] = np.array(ss, np.float32)
    A["CB__expected_index"] = exp
    idx.append({"set": "CB", "tc": "TC-B00-02", "title": "nearest-codebook ties (synthetic normal-quantile "
                "16-entry table rounded to fp16; NOT any official table)", "n_vectors": len(xs),
                "n_expected_outcomes": int(exp.size),
                "arrays": {"CB__codebook_fp16": "ascending codebook", "CB__x_fp32": "x", "CB__s_fp32": "power-of-2 s",
                           "CB__expected_index": "int64 [n, tie_rule] argmin |x/s - c_i|"},
                "axes": {"tie_rule": ties}, "expected_by": "oracle_exact", "labels": labels})


# ============================================================ TC-B00-03 range / overflow
FORMATS_Q = {"int4": (-8, 7, 0), "uint4_z8": (0, 15, 8), "uint4_z3": (0, 15, 3), "int8": (-128, 127, 0),
             "int8_restricted": (-127, 127, 0), "int2": (-2, 1, 0), "int3": (-4, 3, 0)}


def gen_clamp(A, idx):
    rows, labels = [], []
    rules, clamps = ["RNE", "HALF_AWAY_FROM_ZERO"], ["SATURATE", "WRAP", "NONE"]
    for fname, (qmin, qmax, z) in FORMATS_Q.items():
        for s0 in (1.0, 0.1):
            s = float(np.float32(s0))
            lo_v, hi_v = qmin - z, qmax - z
            targets = [(lo_v - 1, "BELOW_MIN_BY_1"), (lo_v - Fr(1, 2), "TIE_HALF_BELOW_MIN"), (lo_v, "AT_MIN"),
                       (0, "ZERO"), (hi_v, "AT_MAX"), (hi_v + Fr(1, 2), "TIE_HALF_ABOVE_MAX"),
                       (hi_v + 1, "ABOVE_MAX_BY_1"), (Fr(10 ** 4) * max(abs(qmax), 1), "FAR_ABOVE"),
                       (-Fr(10 ** 4) * max(abs(qmax), 1), "FAR_BELOW"), (Fr(-1, 2), "NEG_TIE_ZERO")]
            for t, lab in targets:
                x = float(np.float32(float(Fr(t) * Fr(s))))
                rows.append((fname, qmin, qmax, z, x, s))
                labels.append(lab)
    exp = np.zeros((len(rows), len(rules), len(clamps)), np.int64)
    cls = []
    for i, (fname, qmin, qmax, z, x, s) in enumerate(rows):
        for a, r in enumerate(rules):
            for b, c in enumerate(clamps):
                exp[i, a, b] = O.quantize(x, s, z, qmin, qmax, rule=r, clamp=c)
        unc = exp[i, 0, 2]
        cls.append("SATURATED_HIGH" if unc > qmax else "SATURATED_LOW" if unc < qmin else
                   "BOUNDARY_EXACT" if unc in (qmin, qmax) else "IN_RANGE")
    A["CL__qmin"] = np.array([r[1] for r in rows], np.int64)
    A["CL__qmax"] = np.array([r[2] for r in rows], np.int64)
    A["CL__z"] = np.array([r[3] for r in rows], np.int64)
    A["CL__x_fp32"] = np.array([r[4] for r in rows], np.float32)
    A["CL__s_fp32"] = np.array([r[5] for r in rows], np.float32)
    A["CL__expected_code"] = exp
    idx.append({"set": "CL", "tc": "TC-B00-03", "title": "min/max codes, saturation, wrap, far out of range",
                "n_vectors": len(rows), "n_expected_outcomes": int(exp.size),
                "arrays": {"CL__x_fp32": "x", "CL__s_fp32": "s", "CL__qmin": "qmin", "CL__qmax": "qmax",
                           "CL__z": "integer zero-point (added after rounding)",
                           "CL__expected_code": "int64 [n, rule, clamp] (EXACT quotient)"},
                "axes": {"rule": rules, "clamp": clamps}, "format": [r[0] for r in rows],
                "expected_by": "oracle_exact", "labels": labels, "classification": cls,
                "classification_vocabulary": "IN_RANGE | BOUNDARY_EXACT | SATURATED_HIGH | SATURATED_LOW (of the "
                                             "unclamped RNE code); WRAP shows the silent corruption if a kernel "
                                             "masks bits instead of clamping"})


def _policy_cases():
    inf, nan = float("inf"), float("nan")
    cases = []
    for (x, s, lab) in [(0.0, 0.0, "ZERO_SCALE_ZERO_X"), (1.0, 0.0, "ZERO_SCALE_POS_X"),
                        (-1.0, 0.0, "ZERO_SCALE_NEG_X"), (1e-30, 0.0, "ZERO_SCALE_TINY_X"),
                        (1.0, -1.0, "NEGATIVE_SCALE"), (nan, 1.0, "NAN_X"), (inf, 1.0, "POS_INF_X"),
                        (-inf, 1.0, "NEG_INF_X"), (1.0, nan, "NAN_SCALE"), (1.0, inf, "INF_SCALE"),
                        (inf, inf, "INF_X_INF_SCALE"), (nan, 0.0, "NAN_X_ZERO_SCALE")]:
        cases.append((x, s, lab))
    return cases


POLICIES = [(zs, nf) for zs in ("RAISE", "GUARD_ZERO_CODE", "IEEE") for nf in ("RAISE", "SATURATE")]


def gen_policies(A, idx):
    rows, labels = [], []
    for fname in ("int4", "uint4_z8"):
        qmin, qmax, z = FORMATS_Q[fname]
        for x, s, lab in _policy_cases():
            rows.append((fname, qmin, qmax, z, x, s)); labels.append(lab)
    exp = np.zeros((len(rows), len(POLICIES)), np.int64)
    outcome = []
    for i, (fname, qmin, qmax, z, x, s) in enumerate(rows):
        o = []
        for j, (zs, nf) in enumerate(POLICIES):
            try:
                exp[i, j] = O.quantize(x, s, z, qmin, qmax, zero_scale=zs, nonfinite=nf)
                o.append("CODE")
            except O.OracleRaise as e:
                exp[i, j] = SENT
                o.append("RAISE:" + e.kind)
        outcome.append(o)
    A["PO__x_fp32"] = np.array([r[4] for r in rows], np.float32)
    A["PO__s_fp32"] = np.array([r[5] for r in rows], np.float32)
    A["PO__qmin"] = np.array([r[1] for r in rows], np.int64)
    A["PO__qmax"] = np.array([r[2] for r in rows], np.int64)
    A["PO__z"] = np.array([r[3] for r in rows], np.int64)
    A["PO__expected_code"] = exp
    idx.append({"set": "PO", "tc": "TC-B00-03", "title": "zero / negative / NaN / Inf scales and inputs under "
                "explicit policies", "n_vectors": len(rows), "n_expected_outcomes": int(exp.size),
                "arrays": {"PO__x_fp32": "x", "PO__s_fp32": "s", "PO__qmin": "qmin", "PO__qmax": "qmax", "PO__z": "z",
                           "PO__expected_code": f"int64 [n, policy]; {SENT} = expected raise"},
                "axes": {"policy(zero_scale, nonfinite)": [list(p) for p in POLICIES]},
                "format": [r[0] for r in rows], "expected_by": "oracle_exact", "labels": labels,
                "expected_outcome": outcome,
                "classification_vocabulary": "label names the failure class; the native behaviour for these "
                                             "classes is UNKNOWN until B01 and is often undefined (UB)"})


def gen_extreme_scales(A, idx):
    scales = [(2.0 ** -24, "FP16_MIN_SUBNORMAL"), (2.0 ** -20, "FP16_SUBNORMAL"), (2.0 ** -14, "FP16_MIN_NORMAL"),
              (2.0 ** -140, "FP32_SUBNORMAL"), (2.0 ** -126, "FP32_MIN_NORMAL"), (65504.0, "FP16_MAX"),
              (1e30, "HUGE_FP32"), (float(np.finfo(np.float32).max) / 2, "NEAR_FP32_MAX")]
    rows, labels = [], []
    for s0, slab in scales:
        s = float(np.float32(s0))
        for xm, xl in ((3, "X=3s"), (-3, "X=-3s"), (Fr(7, 2), "X=3.5s_TIE")):
            with np.errstate(over="ignore"):
                x = float(np.float32(float(Fr(xm) * Fr(s))))
            if x == 0 or math.isinf(x):
                continue
            rows.append((x, s)); labels.append(f"{slab}/{xl}")
        for x, xl in ((0.5, "X=0.5"), (-0.5, "X=-0.5"), (1e-3, "X=1e-3")):
            rows.append((float(np.float32(x)), s)); labels.append(f"{slab}/{xl}")
    qmin, qmax, z = FORMATS_Q["int4"]
    exp = np.zeros((len(rows), len(O.QUOTIENT_MODES)), np.int64)
    outcome, cls = [], []
    for i, (x, s) in enumerate(rows):
        o = []
        for a, m in enumerate(O.QUOTIENT_MODES):
            try:
                exp[i, a] = O.quantize(x, s, z, qmin, qmax, mode=m, nonfinite="SATURATE")
                o.append("CODE")
            except O.OracleRaise as e:
                exp[i, a] = SENT
                o.append("RAISE:" + e.kind)
        outcome.append(o)
        ref = exp[i, 0]
        bad = [m for a, m in enumerate(O.QUOTIENT_MODES) if exp[i, a] != SENT and exp[i, a] != ref]
        rz = [m for a, m in enumerate(O.QUOTIENT_MODES) if exp[i, a] == SENT]
        cls.append("MODE_DEPENDENT:" + ",".join(bad) if bad else ("FP16_CAST_FAILS:" + ",".join(rz) if rz else
                                                                  "MODE_INVARIANT"))
    A["XS__x_fp32"] = np.array([r[0] for r in rows], np.float32)
    A["XS__s_fp32"] = np.array([r[1] for r in rows], np.float32)
    A["XS__expected_code"] = exp
    idx.append({"set": "XS", "tc": "TC-B00-03", "title": "tiny (subnormal) and huge scales across quotient modes "
                "(int4 [-8,7], RNE, saturate, nonfinite=SATURATE)", "n_vectors": len(rows),
                "n_expected_outcomes": int(exp.size),
                "arrays": {"XS__x_fp32": "x", "XS__s_fp32": "s", "XS__expected_code": "int64 [n, mode]"},
                "axes": {"mode": O.QUOTIENT_MODES}, "expected_by": "oracle_exact", "labels": labels,
                "expected_outcome": outcome, "classification": cls,
                "classification_vocabulary": "MODE_INVARIANT | MODE_DEPENDENT:<modes differing from EXACT> "
                                             "(e.g. reciprocal overflow to inf) | FP16_CAST_FAILS:<modes raising>"})


def gen_scale_cast(A, idx):
    f32max = float(np.finfo(np.float32).max)
    vals = [1.0, 0.1, 65504.0, 65519.0, 65520.0, 65536.0, 1e5, 2.0 ** -14, 2.0 ** -24, 2.0 ** -25,
            float(np.nextafter(np.float32(2.0 ** -25), np.float32(1))), 3 * 2.0 ** -26, 1e-8, 1e-10, 6.0e-5,
            448.0, 464.0, 465.0, 480.0, 1e4, 2.0 ** -6, 2.0 ** -9, 2.0 ** -10, 0.0, -1.0, 2.0 ** -127, 2.0 ** -130,
            2.0 ** 127, f32max, 1.0 + 2.0 ** -8, 1.0 + 2.0 ** -7 + 2.0 ** -8, 3.0 * 2.0 ** 120, 0.75, 57344.0, 61440.0,
            float("inf"), float("nan")]
    vals = [float(np.float32(v)) for v in vals]
    rng = np.random.default_rng(SEED + 3)
    vals += [float(v) for v in (np.exp2(rng.uniform(-30, 20, 24)).astype(np.float32))]
    exp = np.array([[O.cast_scale(v, t) for t in O_SCALE_CASTS] for v in vals], np.float64)
    cls = []
    for i, v in enumerate(vals):
        c = []
        for j, t in enumerate(O_SCALE_CASTS):
            e = exp[i, j]
            if math.isnan(v) or math.isnan(e):
                c.append("NAN")
            elif math.isinf(e) and not math.isinf(v):
                c.append("OVERFLOW_TO_INF")
            elif e == 0 and v != 0:
                c.append("UNDERFLOW_TO_ZERO")
            elif e == v:
                c.append("EXACT")
            elif t.startswith("E4M3") and abs(e) == 448.0 and abs(v) > 448.0:
                c.append("SATURATED")
            else:
                c.append("ROUNDED")
        cls.append(c)
    A["SC__value_fp32"] = np.array(vals, np.float32)
    A["SC__expected"] = exp
    idx.append({"set": "SC", "tc": "TC-B00-03", "title": "scale dtype casts (fp16/bf16/fp8/e8m0): overflow, "
                "underflow, ties", "n_vectors": len(vals), "n_expected_outcomes": int(exp.size),
                "arrays": {"SC__value_fp32": "fp32 scale before cast", "SC__expected": "float64 [n, target]"},
                "axes": {"target": O_SCALE_CASTS}, "expected_by": "oracle_exact", "classification": cls,
                "semantics": "RNE to target; E4M3FN_SAT saturates at +-448, E4M3FN_NAN overflows to NaN; "
                             "E8M0_FLOOR/CEIL = 2^floor/ceil(log2 v) clamped to [2^-127, 2^127], non-positive -> NaN"})


O_SCALE_CASTS = ["FP16", "BF16", "E4M3FN_SAT", "E4M3FN_NAN", "E5M2", "E8M0_FLOOR", "E8M0_CEIL"]


def gen_scale_compute(A, idx):
    f32max = float(np.finfo(np.float32).max)
    rng = np.random.default_rng(SEED + 4)
    groups = [([0.0] * 8, "ALL_ZERO"), ([0.25] * 8, "CONSTANT_POS"), ([-0.25] * 8, "CONSTANT_NEG"),
              ([0.01] * 7 + [100.0], "ONE_OUTLIER"), ([-1.0, -0.5, -0.25, -0.125, -2.0, -0.75, -1.5, -0.1], "ALL_NEG"),
              ([1e-7] * 4 + [-1e-7] * 4, "TINY_SUBNORMAL_FP16_SCALE"), ([1e-9, -2e-9] * 4, "UNDERFLOW_TO_ZERO_SCALE"),
              ([1e6, -1e6] * 4, "OVERFLOW_FP16_SCALE"), ([f32max, -f32max] * 4, "RANGE_OVERFLOWS_FP32"),
              ([7.0 * 0.5] + [0.0] * 7, "EXACT_ABSMAX_7"), ([-8.0, 7.0, 0, 0, 0, 0, 0, 0], "INT4_EXACT_GRID")]
    for i in range(6):
        groups.append(([float(v) for v in rng.standard_normal(8).astype(np.float32)], f"RANDOM_{i}"))
    rules = ["SYM_ABSMAX_DIV_QMAX", "SYM_ABSMAX_DIV_NEG_QMIN", "ASYM_MINMAX_INCLUDE_ZERO"]
    G = np.array([[float(np.float32(v)) for v in g] for g, _ in groups], np.float32)
    es = np.zeros((len(groups), len(rules)), np.float64)
    ez = np.full((len(groups), len(rules)), -1, np.int64)
    cls = []
    for i in range(len(groups)):
        c = []
        for j, r in enumerate(rules):
            s, z = O.compute_scale([float(v) for v in G[i]], r)
            es[i, j] = s
            ez[i, j] = -1 if z is None else z
            c.append("ZERO_SCALE" if s == 0 else "SCALE_OVERFLOW_INF" if math.isinf(s) else
                     "SUBNORMAL_SCALE" if s < 2.0 ** -14 else "NORMAL")
        cls.append(c)
    A["SCC__groups_fp32"] = G
    A["SCC__expected_scale_fp16"] = es
    A["SCC__expected_zero"] = ez
    idx.append({"set": "SCC", "tc": "TC-B00-03", "title": "scale/zero-point computation rules on adversarial groups "
                "(int4)", "n_vectors": len(groups), "n_expected_outcomes": int(es.size + ez.size),
                "arrays": {"SCC__groups_fp32": "[n, 8] group values", "SCC__expected_scale_fp16": "[n, rule] fp16 scale "
                           "(float64 holder)", "SCC__expected_zero": "[n, rule] zero-point, -1 = none/undefined"},
                "axes": {"rule": rules}, "labels": [l for _, l in groups], "classification": cls,
                "semantics": "s computed in fp32 then cast to fp16 (RNE); asym z = clamp(RNE(fl32(-lo/s16)), 0, 15)",
                "expected_by": "oracle_exact"})


def gen_dequant(A, idx):
    scales = [float(np.float16(0.012345)), float(np.float16(1.0009765625)), float(np.float16(4097.0)),
              float(np.float16(8191.0)), 5 * 2.0 ** -24, float(np.float16(0.33325))]
    rows = [(q, z, s) for s in scales for q in range(16) for z in range(16)]
    exp = np.array([[O.dequant(q, z, s, f) for f in O.DEQUANT_FORMULAS] for q, z, s in rows], np.float64)
    cls = []
    for i in range(len(rows)):
        e = exp[i]
        fin = np.isfinite(e)
        if fin.all() and np.all(e == e[0]):
            cls.append("ORDER_INSENSITIVE")
        elif not fin.all() and fin.any():
            cls.append("ORDER_SENSITIVE_OVERFLOW")
        elif not fin.any():
            cls.append("ALL_OVERFLOW")
        else:
            cls.append("ORDER_SENSITIVE_ROUNDING")
    A["DQ__q"] = np.array([r[0] for r in rows], np.int64)
    A["DQ__z"] = np.array([r[1] for r in rows], np.int64)
    A["DQ__s_fp16"] = np.array([r[2] for r in rows], np.float16)
    A["DQ__expected"] = exp
    counts = {c: cls.count(c) for c in sorted(set(cls))}
    idx.append({"set": "DQ", "tc": "TC-B00-03", "title": "dequant order of operations in fp16 (all q, z in [0,15])",
                "n_vectors": len(rows), "n_expected_outcomes": int(exp.size),
                "arrays": {"DQ__q": "code", "DQ__z": "zero-point", "DQ__s_fp16": "scale",
                           "DQ__expected": "float64 [n, formula] exact fp16 result"},
                "axes": {"formula": O.DEQUANT_FORMULAS}, "classification": cls, "classification_counts": counts,
                "expected_by": "oracle_exact"})


def gen_accum(A, idx):
    H31 = 1 << 31
    rng = np.random.default_rng(SEED + 5)
    rnd_a = rng.integers(-128, 128, 4096); rnd_b = rng.integers(-128, 128, 4096)
    cases = [
        ("int8xint8_at_limit", 32, [(-128, -128, 131071)]),
        ("int8xint8_overflow_pos_by_1", 32, [(-128, -128, 131072)]),
        ("int8xint8_neg_fits", 32, [(127, -128, 131072)]),
        ("int8xint8_overflow_neg", 32, [(127, -128, -(-(H31 + 1) // 16256))]),
        ("int8xint8_transient", 32, [(-128, -128, 132072), (127, -128, 2000)]),
        ("int8xint8_saturate_then_zero_then_neg", 32, [(-128, -128, 131072), (0, 5, 100), (-1, 1, 1)]),
        ("int8xint8_multi_saturation", 32, [(127, 127, 140000), (-128, 127, 300000), (127, 127, 200000)]),
        ("int4xint4_at_limit", 32, [(-8, -8, (1 << 25) - 1)]),
        ("int4xint4_overflow_pos", 32, [(-8, -8, 1 << 25)]),
        ("int4xint8_overflow_pos", 32, [(-8, -128, 1 << 21)]),
        ("int4xint8_overflow_neg", 32, [(7, -128, -(-(H31 + 1) // 896))]),
        ("int4xint4_acc16_at_limit", 16, [(-8, -8, 511)]),
        ("int4xint4_acc16_overflow", 16, [(-8, -8, 512)]),
        ("int4xint4_acc16_transient", 16, [(7, 7, 700), (-8, 7, 600)]),
        ("int8xint8_random_k4096", 32, [(int(a), int(b), 1) for a, b in zip(rnd_a, rnd_b)]),
    ]
    off, ra, rb, rc = [0], [], [], []
    exps, meta = [], []
    for name, bits, runs in cases:
        for a, b, c in runs:
            ra.append(a); rb.append(b); rc.append(c)
        off.append(len(ra))
        r = O.int_accumulate(runs, bits)
        lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        if not lo <= r["exact"] <= hi:
            lab = "OVERFLOW_POS" if r["exact"] > hi else "OVERFLOW_NEG"
        elif r["first_overflow_index"] >= 0:
            lab = "TRANSIENT_OVERFLOW"
        else:
            lab = "NO_OVERFLOW"
        exps.append([r["exact"], r["wrap"], r["saturate_per_step"], r["saturate_final"], r["first_overflow_index"]])
        meta.append({"case": name, "acc_bits": bits, "K": sum(c for _, _, c in runs), "classification": lab,
                     "ub_if_signed_c_arithmetic": lab != "NO_OVERFLOW",
                     "wrap_equals_exact": r["wrap"] == r["exact"], "sat_step_equals_exact": r["saturate_per_step"] == r["exact"]})
    A["AC__run_a"] = np.array(ra, np.int64)
    A["AC__run_b"] = np.array(rb, np.int64)
    A["AC__run_count"] = np.array(rc, np.int64)
    A["AC__case_offsets"] = np.array(off, np.int64)
    A["AC__acc_bits"] = np.array([c[1] for c in cases], np.int64)
    A["AC__expected"] = np.array(exps, np.int64)
    idx.append({"set": "AC", "tc": "TC-B00-03", "title": "integer accumulator overflow (int8xint8, int4xint4, "
                "int4xint8; 32- and 16-bit accumulators; long K)", "n_vectors": len(cases),
                "n_expected_outcomes": int(np.array(exps).size),
                "arrays": {"AC__run_a/b/count": "run-length encoding: case c uses runs [off[c], off[c+1]); run j "
                           "expands to count[j] consecutive pairs (a[j], b[j])",
                           "AC__case_offsets": "run offsets", "AC__acc_bits": "accumulator width",
                           "AC__expected": "int64 [case, (exact, wrap, saturate_per_step, saturate_final, "
                                           "first_overflow_index)]; per-step saturation is sequential in index order"},
                "cases": meta, "expected_by": "oracle_exact (Python ints)"})


# ============================================================ TC-B00-04 packing / layout
def _lcm(a, b):
    return a * b // math.gcd(a, b)


PACKINGS = {
    "P1_int4_c8_lsb": dict(bits=4, storage_encoding="TWOS_COMPLEMENT", mode="CONTAINER", bit_order="LSB_FIRST",
                           container_bits=8, endianness="LITTLE"),
    "P2_int4_c8_msb": dict(bits=4, storage_encoding="TWOS_COMPLEMENT", mode="CONTAINER", bit_order="MSB_FIRST",
                           container_bits=8, endianness="LITTLE"),
    "P3_int4_c32_perm_le_offset": dict(bits=4, storage_encoding="OFFSET_BINARY", mode="CONTAINER", bit_order="LSB_FIRST",
                                       container_bits=32, endianness="LITTLE", perm=[0, 2, 4, 6, 1, 3, 5, 7]),
    "P4_int4_c32_perm_be": dict(bits=4, storage_encoding="TWOS_COMPLEMENT", mode="CONTAINER", bit_order="LSB_FIRST",
                                container_bits=32, endianness="BIG", perm=[1, 0, 3, 2, 5, 4, 7, 6]),
    "P5_int3_stream_lsb": dict(bits=3, storage_encoding="TWOS_COMPLEMENT", mode="BITSTREAM", bit_order="LSB_FIRST"),
    "P6_int3_stream_msb": dict(bits=3, storage_encoding="OFFSET_BINARY", mode="BITSTREAM", bit_order="MSB_FIRST"),
    "P7_int3_c32_lsb": dict(bits=3, storage_encoding="TWOS_COMPLEMENT", mode="CONTAINER", bit_order="LSB_FIRST",
                            container_bits=32, endianness="LITTLE"),
    "P8_int2_c8_msb": dict(bits=2, storage_encoding="TWOS_COMPLEMENT", mode="CONTAINER", bit_order="MSB_FIRST",
                           container_bits=8, endianness="LITTLE"),
    "P9_int8_c8": dict(bits=8, storage_encoding="TWOS_COMPLEMENT", mode="CONTAINER", bit_order="LSB_FIRST",
                       container_bits=8, endianness="LITTLE"),
    "P10_uint4_c8_lsb_affine": dict(bits=4, storage_encoding="UNSIGNED", mode="CONTAINER", bit_order="LSB_FIRST",
                                    container_bits=8, endianness="LITTLE"),
}


def make_spec(pname, g, align, scale_rule="CEIL_K_OVER_G", pad_code=0):
    p = dict(PACKINGS[pname])
    E = p["container_bits"] // p["bits"] if p["mode"] == "CONTAINER" else 1
    p.update(group_size=g, k_pad_multiple=_lcm(g, E), pad_code=pad_code, row_alignment_bytes=align,
             scale_count_rule=scale_rule)
    return p


def _qrange(spec):
    b = spec["bits"]
    return (0, (1 << b) - 1) if spec["storage_encoding"] == "UNSIGNED" else (-(1 << (b - 1)), (1 << (b - 1)) - 1)


def _pack_case(A, cases, name, spec, N, K, rng, label, codes=None, affine=False):
    lo, hi = _qrange(spec)
    if codes is None:
        codes = rng.integers(lo, hi + 1, size=(N, K))
    codes = np.asarray(codes, np.int64)
    rows, Kp = O.pack_matrix(codes.tolist(), spec)
    G = -(-K // spec["group_size"]) if spec["scale_count_rule"] == "CEIL_K_OVER_G" else Kp // spec["group_size"]
    scales = np.exp2(rng.uniform(-8, 1, size=(N, G))).astype(np.float16)
    zeros = rng.integers(lo, hi + 1, size=(N, G)) if affine else None
    g = spec["group_size"]
    deq = [[float((Fr(int(codes[n, k])) - (Fr(int(zeros[n, k // g])) if affine else 0)) * Fr(float(scales[n, k // g])))
            for k in range(K)] for n in range(N)]
    A[f"{name}__codes"] = codes.astype(np.int8 if spec["bits"] <= 8 else np.int16)
    A[f"{name}__expected_packed"] = np.array(rows, np.uint8).reshape(N, -1)
    A[f"{name}__scales_fp16"] = scales
    A[f"{name}__expected_dequant_fp32"] = np.array(deq, np.float32)
    if affine:
        A[f"{name}__zeros"] = zeros.astype(np.int8)
    cases.append({"name": name, "N": N, "K": K, "K_padded": Kp, "spec": spec, "label": label,
                  "row_bytes": len(rows[0]), "n_groups": G, "affine": affine})


def gen_packing(A, idx):
    rng = np.random.default_rng(SEED + 6)
    cases = []
    tiles = [15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257]
    for K in tiles:
        for pn in PACKINGS:
            if pn.startswith("P10"):
                continue
            _pack_case(A, cases, f"PT_K{K}_{pn.split('_')[0]}", make_spec(pn, 32, 16), 3, K, rng,
                       f"TILE_K={K}{'_BELOW' if K % 16 == 15 else '_AT' if K % 16 == 0 else '_ABOVE'}")
    for N in [15, 16, 17, 63, 64, 65, 127, 128, 129]:
        for pn in ("P1_int4_c8_lsb", "P3_int4_c32_perm_le_offset"):
            _pack_case(A, cases, f"PN_N{N}_{pn.split('_')[0]}", make_spec(pn, 32, 16), N, 40, rng, f"TILE_N={N}")
    for g in (1, 3, 5, 7, 33, 127, 129):
        for K in (g, g + 1, 2 * g + 3):
            for pn, aff, rule, al in (("P1_int4_c8_lsb", False, "CEIL_K_OVER_G", 1),
                                      ("P3_int4_c32_perm_le_offset", False, "PADDED_K_OVER_G", 4),
                                      ("P5_int3_stream_lsb", False, "CEIL_K_OVER_G", 1),
                                      ("P7_int3_c32_lsb", False, "PADDED_K_OVER_G", 4),
                                      ("P10_uint4_c8_lsb_affine", True, "CEIL_K_OVER_G", 1)):
                _pack_case(A, cases, f"PG_g{g}_K{K}_{pn.split('_')[0]}", make_spec(pn, g, al, rule,
                                                                                  pad_code=8 if aff else 0),
                           2, K, rng, f"ODD_GROUP_g={g}_K={K}", affine=aff)
    # exhaustive: every pair of 4-bit codes / every 8-bit code
    for pn in ("P1_int4_c8_lsb", "P2_int4_c8_msb", "P10_uint4_c8_lsb_affine"):
        sp = make_spec(pn, 2, 1)
        lo, hi = _qrange(sp)
        allc = np.array([[a, b] for a in range(lo, hi + 1) for b in range(lo, hi + 1)])
        _pack_case(A, cases, f"PX_{pn.split('_')[0]}", sp, allc.shape[0], 2, rng, "EXHAUSTIVE_BYTE", codes=allc)
    sp = make_spec("P9_int8_c8", 1, 1)
    _pack_case(A, cases, "PX_P9", sp, 256, 1, rng, "EXHAUSTIVE_BYTE", codes=np.arange(-128, 128).reshape(256, 1))
    idx.append({"set": "PK", "tc": "TC-B00-04", "title": "pack/unpack round trip: tile-boundary shapes, odd group "
                "sizes, padding, alignment, scale/zero metadata, exhaustive byte maps", "n_vectors": len(cases),
                "n_expected_outcomes": len(cases) * 3,
                "arrays": {"<name>__codes": "[N, K] logical codes", "<name>__expected_packed": "[N, row_bytes] uint8 "
                           "(padding + row alignment included)", "<name>__scales_fp16": "[N, n_groups]",
                           "<name>__zeros": "[N, n_groups] (affine cases only)",
                           "<name>__expected_dequant_fp32": "[N, K] (q - z) * s exact"},
                "packings": PACKINGS, "cases": cases, "expected_by": "oracle_exact.pack_matrix (pure Python bits)",
                "classification_vocabulary": "label = boundary position (BELOW/AT/ABOVE a multiple of 16) or odd group"})


def gen_invalid(A, idx):
    rng = np.random.default_rng(SEED + 7)
    base = make_spec("P1_int4_c8_lsb", 32, 16)
    N, K = 4, 100
    codes = rng.integers(-8, 8, size=(N, K))
    rows, Kp = O.pack_matrix(codes.tolist(), base)
    good = np.array(rows, np.uint8)
    G = -(-K // 32)
    sc = np.ones((N, G), np.float16)
    cases = []

    def add(name, op, err, spec=None, packed=None, scales=None, zeros=None, codes_=None, n=N, k=K, base_misalign=0,
            flat=False):
        e = {"name": name, "operation": op, "expected": "RAISE:" + err, "N": n, "K": k,
             "spec": spec or base, "base_misalign_bytes": base_misalign, "flat_packed": flat}
        for key, arr in (("packed", packed), ("scales", scales), ("zeros", zeros), ("codes", codes_)):
            if arr is not None:
                A[f"LI_{name}__{key}"] = arr
                e[key] = f"LI_{name}__{key}"
        cases.append(e)

    add("valid_reference", "validate", "NONE", packed=good, scales=sc)
    cases[-1]["expected"] = "OK"
    add("flat_short_by_1", "validate", "PackedLengthError", packed=good.ravel()[:-1], scales=sc, flat=True)
    add("flat_long_by_1", "validate", "PackedLengthError", packed=np.append(good.ravel(), 0).astype(np.uint8),
        scales=sc, flat=True)
    add("rows_unaligned_stride", "validate", "AlignmentError", packed=good[:, :50].copy(), scales=sc)
    add("rows_aligned_but_wrong_width", "validate", "PackedLengthError", packed=np.zeros((N, 80), np.uint8), scales=sc)
    add("wrong_row_count", "validate", "PackedLengthError", packed=good[:3].copy(), scales=sc)
    add("base_pointer_misaligned", "validate_base16", "AlignmentError", packed=good, scales=sc, base_misalign=1)
    add("scales_one_group_short", "validate", "ScaleCountError", packed=good, scales=sc[:, :-1].copy())
    add("scales_one_group_extra", "validate", "ScaleCountError", packed=good,
        scales=np.ones((N, G + 1), np.float16))
    add("scales_wrong_rows", "validate", "ScaleCountError", packed=good, scales=sc[:3].copy())
    sp3 = make_spec("P3_int4_c32_perm_le_offset", 3, 4)          # k_pad_multiple = lcm(3, 8) = 24
    c3 = rng.integers(-8, 8, size=(2, 25))
    r3, Kp3 = O.pack_matrix(c3.tolist(), sp3)
    add("scales_padded_count_under_ceil_rule", "validate", "ScaleCountError", spec=sp3, n=2, k=25,
        packed=np.array(r3, np.uint8), scales=np.ones((2, Kp3 // 3), np.float16))
    add("valid_ceil_rule_g3", "validate", "NONE", spec=sp3, n=2, k=25, packed=np.array(r3, np.uint8),
        scales=np.ones((2, -(-25 // 3)), np.float16))
    cases[-1]["expected"] = "OK"
    add("zeros_shape_mismatch", "validate", "ScaleCountError", packed=good, scales=sc,
        zeros=np.zeros((N, G - 1), np.int8))
    add("packed_wrong_dtype", "validate", "DtypeError", packed=good.astype(np.uint16), scales=sc)
    add("code_out_of_range_pos", "pack", "CodeRangeError", codes_=np.full((2, 8), 8, np.int64))
    add("code_out_of_range_neg", "pack", "CodeRangeError", codes_=np.full((2, 8), -9, np.int64))
    add("unpack_truncated", "unpack", "PackedLengthError", packed=good.ravel()[:-16].copy())
    add("bad_perm_not_permutation", "pack", "SpecError", codes_=codes[:, :16].copy(),
        spec=dict(make_spec("P3_int4_c32_perm_le_offset", 32, 16), perm=[0, 1, 2, 3, 4, 5, 6, 6]), k=16)
    add("k_pad_not_multiple_of_container", "pack", "SpecError", codes_=codes[:, :16].copy(),
        spec=dict(base, k_pad_multiple=3, group_size=3), k=16)
    add("bits_out_of_range", "pack", "SpecError", codes_=codes[:, :16].copy(), spec=dict(base, bits=9), k=16)
    add("padded_rule_group_mismatch", "pack", "SpecError", codes_=codes[:, :16].copy(),
        spec=dict(base, group_size=3, k_pad_multiple=4, scale_count_rule="PADDED_K_OVER_G"), k=16)
    add("no_padding_allowed_k_not_multiple", "pack", "ShapeError", codes_=codes.copy(), spec=dict(base, pad_code=None))
    add("container_narrower_than_bits", "pack", "SpecError", codes_=codes[:, :16].copy(),
        spec=dict(base, bits=8, k_pad_multiple=1, container_bits=4), k=16)
    add("unknown_bit_order", "pack", "SpecError", codes_=codes[:, :16].copy(), spec=dict(base, bit_order="MIDDLE"), k=16)
    idx.append({"set": "LI", "tc": "TC-B00-04", "title": "invalid layouts that must be detected (raise)",
                "n_vectors": len(cases), "n_expected_outcomes": len(cases), "cases": cases,
                "arrays": {"LI_<name>__packed/scales/zeros/codes": "inputs for each case"},
                "semantics": "operation 'validate' = reference.validate_layout(packed, scales, N, K, spec, zeros); "
                             "'validate_base16' additionally requires a 16-byte aligned base address (packed is "
                             "re-placed at an address = 16*m + base_misalign_bytes); 'pack' = pack_matrix(codes, spec); "
                             "'unpack' = unpack_matrix(packed, N, K, spec)",
                "expected_by": "layout rules stated in the schema/contract (error class names)"})


# ============================================================ driver
def generate():
    A, idx = {}, []
    gen_rounding(A, idx)
    gen_stochastic(A, idx, idx[-1]["labels"])
    gen_codebook(A, idx)
    gen_clamp(A, idx)
    gen_policies(A, idx)
    gen_extreme_scales(A, idx)
    gen_scale_cast(A, idx)
    gen_scale_compute(A, idx)
    gen_dequant(A, idx)
    gen_accum(A, idx)
    gen_packing(A, idx)
    gen_invalid(A, idx)
    index = {"job": "B00", "seed": SEED, "sentinel_raise_int64": int(SENT), "case_sets": idx,
             "arrays": {k: {"dtype": str(v.dtype), "shape": list(v.shape)} for k, v in sorted(A.items())}}
    return A, index


def save_npz_deterministic(path, arrays):
    """npz with fixed zip timestamps and sorted member order -> byte-identical for identical arrays."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for k in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arrays[k]), allow_pickle=False)
            zi = zipfile.ZipInfo(k + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, buf.getvalue())


if __name__ == "__main__":   # used by run.py for an independent-process regeneration
    import json
    out = sys.argv[1]
    A, index = generate()
    save_npz_deterministic(out + ".npz", A)
    json.dump(index, open(out + ".json", "w"), indent=1, sort_keys=True)
