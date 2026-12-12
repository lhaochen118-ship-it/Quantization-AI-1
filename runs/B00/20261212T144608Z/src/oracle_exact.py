"""B00 independent oracle: exact rational arithmetic (fractions.Fraction + Python ints only).

This module computes the EXPECTED outputs stored in adversarial_vectors.npz. It deliberately does
not use numpy for any arithmetic (inputs arrive as Python floats/ints, which convert to Fraction
exactly). The vectorised implementation under test lives in reference_arithmetic.py and must
match this oracle bit-for-bit. Nothing here describes any particular native backend.
"""
import math
from fractions import Fraction as F

# ---------------------------------------------------------------- binary floating formats
# name: (precision p incl. hidden bit, emin of normals, max finite value, overflow default)
FORMATS = {
    "fp32": (24, -126, (2 - F(1, 2 ** 23)) * F(2) ** 127, "INF"),
    "fp16": (11, -14, F(65504), "INF"),
    "bf16": (8, -126, (2 - F(1, 2 ** 7)) * F(2) ** 127, "INF"),
    "e4m3fn": (4, -6, F(448), "SATURATE"),   # OCP FP8 E4M3 (no inf); overflow policy is a contract field
    "e5m2": (3, -14, F(57344), "INF"),
}
INF = float("inf")
NAN = float("nan")


class OracleRaise(Exception):
    """Expected outcome is a raised error; .kind names the classification."""

    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


def floor_log2(a):
    """floor(log2(a)) for a positive Fraction, exactly."""
    e = a.numerator.bit_length() - a.denominator.bit_length()
    while F(2) ** e > a:
        e -= 1
    while F(2) ** (e + 1) <= a:
        e += 1
    return e


def round_half_even_int(n):
    fl = math.floor(n)
    d = n - fl
    if d > F(1, 2):
        return fl + 1
    if d < F(1, 2):
        return fl
    return fl + (fl & 1)


def round_to_format(v, fmt, overflow=None):
    """Correctly rounded (RNE) conversion of a Fraction (or +-inf/nan float) to a binary format.
    Returns a Fraction for finite results, or a float inf/nan."""
    p, emin, maxf, ovf_default = FORMATS[fmt]
    ovf = overflow or ovf_default
    if isinstance(v, float):
        if math.isnan(v):
            return NAN
        if math.isinf(v):
            if ovf == "SATURATE":
                return maxf if v > 0 else -maxf
            if ovf == "NAN":
                return NAN
            return v
        v = F(v)
    if v == 0:
        return F(0)
    sign = 1 if v > 0 else -1
    a = abs(v)
    e = max(floor_log2(a), emin)
    ulp = F(2) ** (e - p + 1)
    r = round_half_even_int(a / ulp) * ulp
    if r > maxf:
        if ovf == "SATURATE":
            return sign * maxf
        if ovf == "NAN":
            return NAN
        return INF if sign > 0 else -INF
    return sign * r


def to_float(v):
    return float(v) if isinstance(v, F) else v


# ---------------------------------------------------------------- code rounding rules
RULES = ["RNE", "HALF_AWAY_FROM_ZERO", "HALF_UP", "HALF_DOWN", "HALF_TOWARD_ZERO", "TRUNC", "FLOOR", "CEIL",
         "FLOOR_ADD_HALF_FP32", "RNE_MAGIC_FP32"]


def round_rule(v, rule):
    """Round an exact Fraction v to an integer under `rule` (exact math unless the rule name says FP32)."""
    if rule == "RNE":
        return round_half_even_int(v)
    if rule == "HALF_AWAY_FROM_ZERO":
        s = 1 if v >= 0 else -1
        return s * math.floor(abs(v) + F(1, 2))
    if rule == "HALF_UP":           # floor(v + 1/2) in exact arithmetic (ties toward +inf)
        return math.floor(v + F(1, 2))
    if rule == "HALF_DOWN":         # ceil(v - 1/2) (ties toward -inf)
        return math.ceil(v - F(1, 2))
    if rule == "HALF_TOWARD_ZERO":
        s = 1 if v >= 0 else -1
        return s * math.ceil(abs(v) - F(1, 2))
    if rule == "TRUNC":
        return math.trunc(v)
    if rule == "FLOOR":
        return math.floor(v)
    if rule == "CEIL":
        return math.ceil(v)
    if rule == "FLOOR_ADD_HALF_FP32":   # floor(fl32(fl32(v) + 0.5)): the float-evaluated floor(x+0.5) idiom
        v32 = round_to_format(v, "fp32")
        return math.floor(round_to_format(v32 + F(1, 2), "fp32"))
    if rule == "RNE_MAGIC_FP32":        # fl32(fl32(fl32(v) + M) - M), M = 1.5*2^23; RNE only for |v| < 2^22
        M = F(3 * 2 ** 22)
        v32 = round_to_format(v, "fp32")
        t = round_to_format(v32 + M, "fp32")
        r = round_to_format(t - M, "fp32")
        assert r.denominator == 1
        return int(r)
    raise ValueError(rule)


def stochastic_round(v, u):
    """floor(v + u), u a dyadic rational in [0, 1)."""
    return math.floor(v + u)


# ---------------------------------------------------------------- quotient (x / s) computation modes
QUOTIENT_MODES = ["EXACT", "FP32_DIV", "FP32_MUL_RECIP", "FP16_DIV", "FP16_MUL_RECIP"]


def _fin(v):
    return isinstance(v, F)


def _mul(a, b):
    if _fin(a) and _fin(b):
        return a * b
    if (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
        return NAN
    if (a == 0) or (b == 0):
        return NAN  # 0 * inf
    sa = 1 if a > 0 else -1
    sb = 1 if b > 0 else -1
    return INF if sa * sb > 0 else -INF


def quotient(x, s, mode):
    """x, s: Python floats that are exactly representable in the operand dtype. Returns Fraction or inf.
    Division by zero is not handled here (zero-scale policy is applied by the caller)."""
    X, S = F(x), F(s)
    if mode == "EXACT":
        return X / S
    if mode == "FP32_DIV":
        return round_to_format(round_to_format(X, "fp32") / round_to_format(S, "fp32"), "fp32")
    if mode == "FP32_MUL_RECIP":
        r = round_to_format(1 / round_to_format(S, "fp32"), "fp32")
        return round_to_format(_mul(round_to_format(X, "fp32"), r), "fp32")
    if mode == "FP16_DIV":
        X16, S16 = round_to_format(X, "fp16"), round_to_format(S, "fp16")
        if not _fin(X16) or not _fin(S16):
            raise OracleRaise("OPERAND_OVERFLOW_FP16")
        if S16 == 0:
            raise OracleRaise("SCALE_UNDERFLOW_TO_ZERO_FP16")
        return round_to_format(X16 / S16, "fp16")
    if mode == "FP16_MUL_RECIP":
        X16, S16 = round_to_format(X, "fp16"), round_to_format(S, "fp16")
        if not _fin(X16) or not _fin(S16):
            raise OracleRaise("OPERAND_OVERFLOW_FP16")
        if S16 == 0:
            raise OracleRaise("SCALE_UNDERFLOW_TO_ZERO_FP16")
        r = round_to_format(1 / S16, "fp16")
        return round_to_format(_mul(X16, r), "fp16")
    raise ValueError(mode)


def quantize(x, s, z, qmin, qmax, rule="RNE", mode="EXACT", clamp="SATURATE", zero_scale="RAISE",
             nonfinite="RAISE", u=None):
    """Scalar quantizer semantics:  q = clamp(round(Q(x, s)) + z).

    zero_scale: RAISE | GUARD_ZERO_CODE (q = z) | IEEE (x/0 -> +-inf, 0/0 -> NaN, then nonfinite policy)
    nonfinite:  RAISE | SATURATE (+inf->qmax, -inf->qmin, NaN->z)
    clamp:      SATURATE | WRAP (two's-complement wrap into [qmin, qmax]) | NONE
    """
    for val in (x, s):
        if math.isnan(val) or math.isinf(val):
            if nonfinite == "RAISE":
                raise OracleRaise("NONFINITE_INPUT")
    if s < 0:
        raise OracleRaise("NEGATIVE_SCALE")
    if s == 0 and not math.isnan(x):
        if zero_scale == "RAISE":
            raise OracleRaise("ZERO_SCALE")
        if zero_scale == "GUARD_ZERO_CODE":
            return z
        v = NAN if x == 0 else (INF if x > 0 else -INF)
    elif math.isnan(x) or math.isnan(s):
        v = NAN
    elif math.isinf(x) and math.isinf(s):
        v = NAN
    elif math.isinf(x):
        v = x
    elif math.isinf(s):
        v = F(0)
    else:
        v = quotient(x, s, mode)
    if not _fin(v):
        if nonfinite == "RAISE":
            raise OracleRaise("NONFINITE_QUOTIENT")
        if math.isnan(v):
            return z
        return qmax if v > 0 else qmin
    r = stochastic_round(v, F(u)) if u is not None else round_rule(v, rule)
    q = r + z
    if clamp == "SATURATE":
        return min(max(q, qmin), qmax)
    if clamp == "WRAP":
        span = qmax - qmin + 1
        return (q - qmin) % span + qmin
    return q


def nearest_codebook(v, codebook, tie="LOW_INDEX"):
    """Nearest-entry index for exact Fraction v; codebook sorted ascending (Fractions)."""
    d = [abs(v - c) for c in codebook]
    m = min(d)
    idx = [i for i, di in enumerate(d) if di == m]
    if tie == "LOW_INDEX":
        return idx[0]
    if tie == "HIGH_INDEX":
        return idx[-1]
    if tie == "EVEN_INDEX":
        ev = [i for i in idx if i % 2 == 0]
        return ev[0] if ev else idx[0]
    raise ValueError(tie)


# ---------------------------------------------------------------- integer accumulation
def int_accumulate(runs, acc_bits):
    """runs: list of (a, b, count) meaning `count` consecutive products a*b in index order.
    Returns dict with exact sum, two's-complement wrap, per-step saturation (sequential, index order)
    and final saturation, all for a signed acc_bits accumulator starting at 0."""
    lo, hi = -(1 << (acc_bits - 1)), (1 << (acc_bits - 1)) - 1
    exact, sat = 0, 0
    first_overflow = None
    pos = 0
    for a, b, c in runs:
        p = a * b
        if first_overflow is None and p != 0:
            # first index i (0-based within run) where exact partial sum leaves the range
            if p > 0 and exact + p * c > hi:
                first_overflow = pos + (hi - exact) // p
            elif p < 0 and exact + p * c < lo:
                first_overflow = pos + (exact - lo) // (-p)
        exact += p * c
        # constant-sign run: sequential clamp(s + p) applied c times == clamp(s + c*p) for s in range
        sat = min(max(sat + p * c, lo), hi)
        pos += c
    wrap = ((exact - lo) % (1 << acc_bits)) + lo
    return {"exact": exact, "wrap": wrap, "saturate_per_step": sat, "saturate_final": min(max(exact, lo), hi),
            "overflows": not (lo <= exact <= hi) or first_overflow is not None,
            "first_overflow_index": -1 if first_overflow is None else first_overflow}


# ---------------------------------------------------------------- dequantisation order of operations
DEQUANT_FORMULAS = ["SUB_THEN_MUL_FP16", "MUL_THEN_SUB_FP16", "FMA_FP16", "MUL_THEN_SUB_FP32_CAST_FP16"]


def dequant(q, z, s, formula):
    Q, Z, S = F(q), F(z), F(s)
    r16 = lambda t: round_to_format(t, "fp16")
    r32 = lambda t: round_to_format(t, "fp32")

    def sub(a, b, rnd):
        if _fin(a) and _fin(b):
            return rnd(a - b)
        if isinstance(a, float) and isinstance(b, float) and a == b:
            return NAN  # inf - inf
        if isinstance(a, float):
            return a
        return -b

    if formula == "SUB_THEN_MUL_FP16":       # fl16((q - z) * s), q - z exact small int
        return to_float(r16((Q - Z) * S))
    if formula == "MUL_THEN_SUB_FP16":       # fl16(fl16(q*s) - fl16(z*s)); also q*s + m with m = -fl16(z*s)
        return to_float(sub(r16(Q * S), r16(Z * S), r16))
    if formula == "FMA_FP16":                # fma(q, s, -fl16(z*s)) rounded once to fp16
        zs = r16(Z * S)
        if not _fin(zs):            # q*s is finite (exact); finite - inf = -inf
            return -zs
        return to_float(r16(Q * S - zs))
    if formula == "MUL_THEN_SUB_FP32_CAST_FP16":
        return to_float(r16(sub(r32(Q * S), r32(Z * S), r32)))
    raise ValueError(formula)


# ---------------------------------------------------------------- scale dtype casts
def cast_scale(v, target):
    """v: Python float (exact fp32 value). target: FP16 | BF16 | E4M3FN_SAT | E4M3FN_NAN | E5M2 |
    E8M0_FLOOR | E8M0_CEIL. Returns a Python float (exact) or inf/nan."""
    if target == "FP16":
        return to_float(round_to_format(F(v) if math.isfinite(v) else v, "fp16"))
    if target == "BF16":
        return to_float(round_to_format(F(v) if math.isfinite(v) else v, "bf16"))
    if target == "E4M3FN_SAT":
        return to_float(round_to_format(F(v) if math.isfinite(v) else v, "e4m3fn", "SATURATE"))
    if target == "E4M3FN_NAN":
        return to_float(round_to_format(F(v) if math.isfinite(v) else v, "e4m3fn", "NAN"))
    if target == "E5M2":
        return to_float(round_to_format(F(v) if math.isfinite(v) else v, "e5m2"))
    if target in ("E8M0_FLOOR", "E8M0_CEIL"):
        # unsigned power-of-two scale 2^k, k in [-127, 127]; non-positive / non-finite -> NaN encoding
        if not math.isfinite(v) or v <= 0:
            return NAN
        a = F(v)
        k = floor_log2(a)
        if target == "E8M0_CEIL" and F(2) ** k != a:
            k += 1
        k = min(max(k, -127), 127)
        return float(F(2) ** k)
    raise ValueError(target)


# ---------------------------------------------------------------- scale computation rules
def compute_scale(group, rule, bits=4):
    """group: list of Python floats (fp32 values). Scale computed in fp32 then cast to fp16 (RNE).
    Returns (scale16 float, zero_point int or None)."""
    qmax_s, qmin_s = (1 << (bits - 1)) - 1, -(1 << (bits - 1))
    r32 = lambda t: round_to_format(t, "fp32")
    r16 = lambda t: round_to_format(t, "fp16")
    G = [F(g) for g in group]
    if rule == "SYM_ABSMAX_DIV_QMAX":
        s = r16(r32(max(abs(g) for g in G) / qmax_s))
        return to_float(s), None
    if rule == "SYM_ABSMAX_DIV_NEG_QMIN":
        s = r16(r32(max(abs(g) for g in G) / (-qmin_s)))
        return to_float(s), None
    if rule == "ASYM_MINMAX_INCLUDE_ZERO":
        qm = (1 << bits) - 1
        lo, hi = min(min(G), F(0)), max(max(G), F(0))
        rng = r32(hi - lo)
        s = r16(r32(rng / qm)) if _fin(rng) else rng
        if not _fin(s) or s == 0:
            return to_float(s), (0 if (_fin(s) and s == 0) else None)
        z = round_half_even_int(r32(-lo / s))
        return to_float(s), min(max(z, 0), qm)
    raise ValueError(rule)


# ---------------------------------------------------------------- packing (pure Python bit manipulation)
def storage_code(q, bits, encoding):
    if encoding == "TWOS_COMPLEMENT":
        return q % (1 << bits)
    if encoding == "OFFSET_BINARY":
        return q + (1 << (bits - 1))
    if encoding == "UNSIGNED":
        return q
    raise ValueError(encoding)


def pack_row(ucodes, bits, mode, bit_order, container_bits=8, endianness="LITTLE", perm=None):
    """Pack one row of unsigned storage codes into bytes (list of ints)."""
    out = []
    if mode == "BITSTREAM":
        nbits = len(ucodes) * bits
        buf = [0] * ((nbits + 7) // 8)
        for i, c in enumerate(ucodes):
            for b in range(bits):
                bit = (c >> b) & 1
                if bit_order == "LSB_FIRST":
                    pos = i * bits + b
                    buf[pos // 8] |= bit << (pos % 8)
                else:  # MSB_FIRST: element bits written most-significant first, bytes filled from bit 7
                    pos = i * bits + (bits - 1 - b)
                    buf[pos // 8] |= bit << (7 - pos % 8)
        return buf
    E = container_bits // bits
    assert len(ucodes) % E == 0
    perm = perm or list(range(E))
    for c0 in range(0, len(ucodes), E):
        word = 0
        for j in range(E):
            slot = perm[j]
            shift = slot * bits if bit_order == "LSB_FIRST" else container_bits - (slot + 1) * bits
            word |= ucodes[c0 + j] << shift
        out.extend(word.to_bytes(container_bits // 8, "little" if endianness == "LITTLE" else "big"))
    return out


def pack_matrix(codes, spec):
    """codes: list of rows (signed or unsigned logical codes). spec: layout dict (see reference)."""
    K = len(codes[0])
    m = spec["k_pad_multiple"]
    Kp = -(-K // m) * m
    rows = []
    for row in codes:
        r = list(row) + [spec["pad_code"]] * (Kp - K)
        u = [storage_code(q, spec["bits"], spec["storage_encoding"]) for q in r]
        b = pack_row(u, spec["bits"], spec["mode"], spec["bit_order"], spec.get("container_bits", 8),
                     spec.get("endianness", "LITTLE"), spec.get("perm"))
        al = spec["row_alignment_bytes"]
        b = b + [0] * ((-len(b)) % al)
        rows.append(b)
    return rows, Kp
