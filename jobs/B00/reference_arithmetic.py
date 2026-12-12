"""B00 reference arithmetic (vectorised numpy implementation of the kernel-contract semantics).

This is the "main implementation" whose behaviour the adversarial vectors pin down. Expected values
are produced independently by oracle_exact.py (fractions.Fraction / Python ints); the B00 tests assert
that this module reproduces them bit-for-bit. Nothing here describes any particular native backend:
every policy below is a *parameter* that a backend contract (B01) must fix.

Numerical notes (proved in comments, checked by the tests):
* EXACT quotient mode evaluates x/s in float64 for fp16/fp32 operands. For |x/s| < 2^28 the float64
  quotient lies on the same side of every half-integer and integer as the exact rational quotient
  (the nonzero distance |x/s - m/2| is >= 2^-25 absolute when |x/s| >= ~1, and >= 2^-48 relative
  otherwise, both larger than the float64 rounding error), and it is exactly a tie/integer iff the
  rational is. Hence all integer rounding rules below are exact in EXACT mode for |x/s| < 2^28;
  larger quotients only matter through clamping, where the side cannot change the result.
* Casting the float64 quotient to float32 equals correctly rounded fp32 division (double rounding is
  innocuous for division since 53 >= 2*24+2). numpy float16 arithmetic computes in float32 and
  rounds once more, which is likewise innocuous (24 >= 2*11+2).
* Half-rules use f = floor(v), d = v - f (exact in binary floating point) and compare d with 0.5,
  never the float expression floor(v + 0.5) (which double-rounds); that idiom is provided separately
  as FLOOR_ADD_HALF_FP32 because implementations use it.
"""
import math
import numpy as np

RULES = ["RNE", "HALF_AWAY_FROM_ZERO", "HALF_UP", "HALF_DOWN", "HALF_TOWARD_ZERO", "TRUNC", "FLOOR", "CEIL",
         "FLOOR_ADD_HALF_FP32", "RNE_MAGIC_FP32"]
QUOTIENT_MODES = ["EXACT", "FP32_DIV", "FP32_MUL_RECIP", "FP16_DIV", "FP16_MUL_RECIP"]
DEQUANT_FORMULAS = ["SUB_THEN_MUL_FP16", "MUL_THEN_SUB_FP16", "FMA_FP16", "MUL_THEN_SUB_FP32_CAST_FP16"]
SCALE_CASTS = ["FP16", "BF16", "E4M3FN_SAT", "E4M3FN_NAN", "E5M2", "E8M0_FLOOR", "E8M0_CEIL"]


class QuantError(ValueError):
    """Raised when a quantizer policy says 'RAISE'. .kind matches the oracle classification."""

    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


class LayoutError(ValueError):
    pass


class SpecError(LayoutError):
    pass


class PackedLengthError(LayoutError):
    pass


class AlignmentError(LayoutError):
    pass


class ScaleCountError(LayoutError):
    pass


class ShapeError(LayoutError):
    pass


class CodeRangeError(LayoutError):
    pass


class DtypeError(LayoutError):
    pass


def _quiet():
    return np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore")


# ------------------------------------------------------------------ float format rounding (numpy)
_FMT = {"fp16": (11, -14, 65504.0), "bf16": (8, -126, float(np.finfo(np.float32).max)),
        "e4m3fn": (4, -6, 448.0), "e5m2": (3, -14, 57344.0), "fp32": (24, -126, float(np.finfo(np.float32).max))}


def round_to_format(x, fmt, overflow="INF"):
    """RNE rounding of float64 values to a binary format with precision p, via frexp/rint/ldexp.
    bf16 maximum here is approximated by fp32 max for the overflow test (values above bf16 max but
    below fp32 max round to inf correctly because ldexp(rint) reaches 2^128)."""
    p, emin, maxf = _FMT[fmt]
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    with _quiet():
        fin = np.isfinite(x)
        a = np.abs(np.where(fin, x, 0.0))
        _, e = np.frexp(a)              # a = m * 2^e, m in [0.5, 1)  => floor(log2 a) = e - 1
        e = np.maximum(e - 1, emin)
        r = np.ldexp(np.rint(np.ldexp(a, -(e - p + 1))), e - p + 1)
        r = np.where(a == 0, 0.0, r)
        if fmt == "bf16":
            ovf = r >= 2.0 ** 128
        else:
            ovf = r > maxf
        if overflow == "SATURATE":
            r = np.where(ovf, maxf, r)
        elif overflow == "NAN":
            r = np.where(ovf, np.nan, r)
        else:
            r = np.where(ovf, np.inf, r)
        out[...] = np.copysign(r, x)
        out[~fin] = x[~fin]
        if overflow == "SATURATE":
            out[np.isinf(x)] = np.copysign(maxf, x[np.isinf(x)])
        elif overflow == "NAN":
            out[np.isinf(x)] = np.nan
    return out


def cast_scale(v, target):
    """Cast float32 scale values to a scale dtype; returns float64 holding the exact result."""
    v = np.asarray(v, dtype=np.float32)
    with _quiet():
        if target == "FP16":
            return v.astype(np.float16).astype(np.float64)
        if target == "BF16":
            return round_to_format(v.astype(np.float64), "bf16")
        if target == "E4M3FN_SAT":
            return round_to_format(v.astype(np.float64), "e4m3fn", "SATURATE")
        if target == "E4M3FN_NAN":
            return round_to_format(v.astype(np.float64), "e4m3fn", "NAN")
        if target == "E5M2":
            return round_to_format(v.astype(np.float64), "e5m2", "INF")
        if target in ("E8M0_FLOOR", "E8M0_CEIL"):
            a = v.astype(np.float64)
            ok = np.isfinite(a) & (a > 0)
            m, e = np.frexp(np.where(ok, a, 1.0))
            k = e - 1
            if target == "E8M0_CEIL":
                k = np.where(m == 0.5, k, k + 1)
            k = np.clip(k, -127, 127)
            return np.where(ok, np.ldexp(1.0, k), np.nan)
    raise ValueError(target)


# ------------------------------------------------------------------ quotient and integer rounding
def compute_quotient(x, s, mode):
    """x, s float arrays (values representable in their dtype). Returns float64 array (inf allowed).
    Raises QuantError for FP16 modes whose operands overflow / underflow in the fp16 cast."""
    x = np.asarray(x)
    s = np.asarray(s)
    with _quiet():
        if mode == "EXACT":
            return x.astype(np.float64) / s.astype(np.float64)
        if mode == "FP32_DIV":
            return (x.astype(np.float32) / s.astype(np.float32)).astype(np.float64)
        if mode == "FP32_MUL_RECIP":
            r = np.float32(1.0) / s.astype(np.float32)
            return (x.astype(np.float32) * r).astype(np.float64)
        if mode in ("FP16_DIV", "FP16_MUL_RECIP"):
            x16 = x.astype(np.float16)
            s16 = s.astype(np.float16)
            if np.any(~np.isfinite(x16) & np.isfinite(x)) or np.any(~np.isfinite(s16) & np.isfinite(s)):
                raise QuantError("OPERAND_OVERFLOW_FP16")
            if np.any((s16 == 0) & (s != 0)):
                raise QuantError("SCALE_UNDERFLOW_TO_ZERO_FP16")
            if mode == "FP16_DIV":
                return (x16 / s16).astype(np.float64)
            return (x16 * (np.float16(1.0) / s16)).astype(np.float64)
    raise ValueError(mode)


def round_codes(v, rule):
    """Round float64 quotients to integers (returned as float64 holding integers)."""
    v = np.asarray(v, dtype=np.float64)
    with _quiet():
        if rule == "RNE":
            return np.rint(v)
        if rule == "TRUNC":
            return np.trunc(v)
        if rule == "FLOOR":
            return np.floor(v)
        if rule == "CEIL":
            return np.ceil(v)
        if rule in ("FLOOR_ADD_HALF_FP32", "RNE_MAGIC_FP32"):
            v32 = v.astype(np.float32)
            if rule == "FLOOR_ADD_HALF_FP32":
                return np.floor(v32 + np.float32(0.5)).astype(np.float64)
            M = np.float32(12582912.0)  # 1.5 * 2^23
            t = v32 + M
            return (t - M).astype(np.float64)
        f = np.floor(v)
        d = v - f                       # exact
        up = d > 0.5
        tie = d == 0.5
        if rule == "HALF_UP":
            return f + (up | tie)
        if rule == "HALF_DOWN":
            return f + up
        if rule == "HALF_AWAY_FROM_ZERO":
            return f + (up | (tie & (v > 0)))
        if rule == "HALF_TOWARD_ZERO":
            return f + (up | (tie & (v < 0)))
    raise ValueError(rule)


def stochastic_round(v, u):
    """floor(v + u) evaluated exactly as floor(v) + (frac(v) >= 1 - u); v must be an exact float value
    (use a float quotient mode), u dyadic in [0, 1)."""
    v = np.asarray(v, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    f = np.floor(v)
    return f + ((v - f) >= (1.0 - u))


def quantize(x, s, z, qmin, qmax, rule="RNE", mode="EXACT", clamp="SATURATE", zero_scale="RAISE",
             nonfinite="RAISE", u=None):
    """Vectorised q = clamp(round(Q(x, s)) + z). Policies mirror oracle_exact.quantize."""
    x = np.atleast_1d(np.asarray(x))
    s = np.broadcast_to(np.atleast_1d(np.asarray(s)), x.shape)
    z = np.broadcast_to(np.atleast_1d(np.asarray(z, dtype=np.int64)), x.shape)
    xf = x.astype(np.float64)
    sf = s.astype(np.float64)
    nonfin_in = ~np.isfinite(xf) | ~np.isfinite(sf)
    if nonfinite == "RAISE" and np.any(nonfin_in):
        raise QuantError("NONFINITE_INPUT")
    if np.any(sf < 0):
        raise QuantError("NEGATIVE_SCALE")
    zero = (sf == 0) & ~np.isnan(xf)
    if zero_scale == "RAISE" and np.any(zero):
        raise QuantError("ZERO_SCALE")
    regular = np.isfinite(xf) & np.isfinite(sf) & (sf != 0)
    v = np.full(x.shape, np.nan)
    with _quiet():
        if np.any(regular):
            v[regular] = compute_quotient(x[regular], s[regular], mode)
        irr = ~regular
        v[irr] = xf[irr] / sf[irr]          # IEEE semantics: x/0 -> +-inf, 0/0 -> nan, x/inf -> 0, inf/x -> inf
        zs = np.isinf(sf) & np.isfinite(xf)
        v[zs] = 0.0
    if zero_scale == "GUARD_ZERO_CODE":
        guard = zero
    else:
        guard = np.zeros(x.shape, bool)
    bad = ~np.isfinite(v) & ~guard
    if nonfinite == "RAISE" and np.any(bad):
        raise QuantError("NONFINITE_QUOTIENT")
    vv = np.where(np.isfinite(v), v, 0.0)
    if u is not None:
        r = stochastic_round(vv, np.broadcast_to(np.atleast_1d(u), x.shape))
    else:
        r = round_codes(vv, rule)
    # saturate before integer conversion so huge quotients cannot overflow int64
    r = np.clip(r, -2.0 ** 40, 2.0 ** 40).astype(np.int64)
    q = r + z
    if clamp == "SATURATE":
        q = np.clip(q, qmin, qmax)
    elif clamp == "WRAP":
        q = (q - qmin) % (qmax - qmin + 1) + qmin
    q = np.where(np.isposinf(v), qmax, q)
    q = np.where(np.isneginf(v), qmin, q)
    q = np.where(np.isnan(v), z, q)
    q = np.where(guard, z, q)
    return q


def nearest_codebook(v, codebook, tie="LOW_INDEX"):
    """Index of nearest codebook entry (codebook strictly ascending). Implemented by comparing v with the
    midpoints of adjacent entries (exact in float64 for fp16/fp32 entries) - never by subtracting, since
    |v - c| is inexact when v is tiny relative to c."""
    v = np.asarray(v, dtype=np.float64)
    cb = np.asarray(codebook, dtype=np.float64)
    if np.any(np.diff(cb) <= 0):
        raise ValueError("codebook must be strictly ascending")
    mids = (cb[:-1] + cb[1:]) / 2
    lo = np.searchsorted(mids, v, side="left")      # number of midpoints < v  -> ties go to the lower index
    hi = np.searchsorted(mids, v, side="right")     # number of midpoints <= v -> ties go to the higher index
    if tie == "LOW_INDEX":
        return lo
    if tie == "HIGH_INDEX":
        return hi
    if tie == "EVEN_INDEX":
        return np.where((lo != hi) & (lo % 2 == 1), hi, lo)
    raise ValueError(tie)


# ------------------------------------------------------------------ dequantisation order of operations
def dequant(q, z, s, formula):
    q = np.asarray(q, dtype=np.int64)
    z = np.asarray(z, dtype=np.int64)
    s16 = np.asarray(s, dtype=np.float16)
    with _quiet():
        if formula == "SUB_THEN_MUL_FP16":
            return ((q - z).astype(np.float16) * s16).astype(np.float64)
        if formula == "MUL_THEN_SUB_FP16":
            return (q.astype(np.float16) * s16 - z.astype(np.float16) * s16).astype(np.float64)
        if formula == "FMA_FP16":
            zs = (z.astype(np.float16) * s16).astype(np.float64)
            exact = q.astype(np.float64) * s16.astype(np.float64) - zs     # exact in float64
            return exact.astype(np.float16).astype(np.float64)
        if formula == "MUL_THEN_SUB_FP32_CAST_FP16":
            s32 = s16.astype(np.float32)
            return (q.astype(np.float32) * s32 - z.astype(np.float32) * s32).astype(np.float16).astype(np.float64)
    raise ValueError(formula)


# ------------------------------------------------------------------ scale computation
def compute_scale(group, rule, bits=4):
    g = np.asarray(group, dtype=np.float32)
    with _quiet():
        if rule in ("SYM_ABSMAX_DIV_QMAX", "SYM_ABSMAX_DIV_NEG_QMIN"):
            div = np.float32((1 << (bits - 1)) - 1 if rule == "SYM_ABSMAX_DIV_QMAX" else 1 << (bits - 1))
            s = (np.max(np.abs(g)) / div).astype(np.float16)
            return float(s), None
        if rule == "ASYM_MINMAX_INCLUDE_ZERO":
            qm = (1 << bits) - 1
            lo = np.minimum(g.min(), np.float32(0))
            hi = np.maximum(g.max(), np.float32(0))
            s = ((hi - lo) / np.float32(qm)).astype(np.float16)
            if not np.isfinite(s) or s == 0:
                return float(s), (0 if s == 0 else None)
            zq = np.rint(-lo / np.float32(s))
            return float(s), int(np.clip(zq, 0, qm))
    raise ValueError(rule)


# ------------------------------------------------------------------ integer accumulation
def int_dot(a, b, acc_bits=32, mode="wrap", chunk=1 << 20, state=None):
    """Dot product of integer vectors with a signed acc_bits accumulator.
    mode: exact | wrap | saturate_final | saturate_per_step (sequential, index order)."""
    lo, hi = -(1 << (acc_bits - 1)), (1 << (acc_bits - 1)) - 1
    a = np.asarray(a)
    b = np.asarray(b)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("a, b must be equal-length 1-D")
    if mode in ("exact", "wrap", "saturate_final"):
        tot = 0
        for i in range(0, a.size, chunk):
            tot += int(np.sum(a[i:i + chunk].astype(np.int64) * b[i:i + chunk].astype(np.int64)))
        if mode == "exact":
            return tot
        if mode == "saturate_final":
            return min(max(tot, lo), hi)
        return ((tot - lo) % (1 << acc_bits)) + lo
    if mode != "saturate_per_step":
        raise ValueError(mode)
    s = 0 if state is None else state
    for i in range(0, a.size, chunk):
        p = a[i:i + chunk].astype(np.int64) * b[i:i + chunk].astype(np.int64)
        j = 0
        while j < p.size:
            c = s + np.cumsum(p[j:])
            out = np.flatnonzero((c > hi) | (c < lo))
            if out.size == 0:
                s = int(c[-1])
                break
            k = j + int(out[0])
            s = hi if c[out[0]] > hi else lo
            # while saturated, same-direction products keep the value pinned: skip to the next product
            # of opposite sign (or zero products, which keep it pinned too)
            rest = p[k + 1:]
            opp = np.flatnonzero(rest < 0) if s == hi else np.flatnonzero(rest > 0)
            if opp.size == 0:
                j = p.size
                break
            j = k + 1 + int(opp[0])
    return s


# ------------------------------------------------------------------ packing / layout
def _gcd_lcm(a, b):
    return a * b // math.gcd(a, b)


def code_range(bits, encoding):
    if encoding == "TWOS_COMPLEMENT" or encoding == "OFFSET_BINARY":
        return -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    if encoding == "UNSIGNED":
        return 0, (1 << bits) - 1
    raise SpecError(f"unknown storage encoding {encoding}")


def to_storage(q, bits, encoding):
    q = np.asarray(q, dtype=np.int64)
    if encoding == "TWOS_COMPLEMENT":
        return (q & ((1 << bits) - 1)).astype(np.uint64)
    if encoding == "OFFSET_BINARY":
        return (q + (1 << (bits - 1))).astype(np.uint64)
    return q.astype(np.uint64)


def from_storage(u, bits, encoding):
    u = np.asarray(u, dtype=np.int64)
    if encoding == "TWOS_COMPLEMENT":
        return np.where(u >= (1 << (bits - 1)), u - (1 << bits), u)
    if encoding == "OFFSET_BINARY":
        return u - (1 << (bits - 1))
    return u


def validate_spec(spec):
    bits = spec.get("bits")
    if not isinstance(bits, int) or not 1 <= bits <= 8:
        raise SpecError(f"bits must be an int in [1, 8], got {bits!r}")
    if spec.get("mode") not in ("CONTAINER", "BITSTREAM"):
        raise SpecError("mode must be CONTAINER or BITSTREAM")
    if spec.get("bit_order") not in ("LSB_FIRST", "MSB_FIRST"):
        raise SpecError("bit_order must be LSB_FIRST or MSB_FIRST")
    code_range(bits, spec.get("storage_encoding"))
    m = spec.get("k_pad_multiple")
    if not isinstance(m, int) or m < 1:
        raise SpecError("k_pad_multiple must be a positive int")
    g = spec.get("group_size")
    if not isinstance(g, int) or g < 1:
        raise SpecError("group_size must be a positive int")
    if spec.get("row_alignment_bytes", 1) < 1:
        raise SpecError("row_alignment_bytes must be >= 1")
    if spec["mode"] == "CONTAINER":
        cb = spec.get("container_bits", 8)
        if cb not in (8, 16, 32, 64) or cb < bits:
            raise SpecError("container_bits must be 8/16/32/64 and >= bits")
        E = cb // bits
        if m % E:
            raise SpecError(f"k_pad_multiple {m} not a multiple of elements per container {E}")
        perm = spec.get("perm")
        if perm is not None and sorted(perm) != list(range(E)):
            raise SpecError("perm must be a permutation of range(elements_per_container)")
        if spec.get("endianness", "LITTLE") not in ("LITTLE", "BIG"):
            raise SpecError("endianness must be LITTLE or BIG")
    if spec.get("scale_count_rule", "CEIL_K_OVER_G") not in ("CEIL_K_OVER_G", "PADDED_K_OVER_G"):
        raise SpecError("unknown scale_count_rule")
    if spec.get("scale_count_rule") == "PADDED_K_OVER_G" and m % g:
        raise SpecError("PADDED_K_OVER_G requires k_pad_multiple to be a multiple of group_size")


def padded_k(K, spec):
    m = spec["k_pad_multiple"]
    Kp = -(-K // m) * m
    if spec.get("pad_code") is None and Kp != K:
        raise ShapeError(f"K={K} not a multiple of {m} and the layout forbids padding")
    return Kp


def row_bytes(Kp, spec):
    if spec["mode"] == "BITSTREAM":
        nb = -(-Kp * spec["bits"] // 8)
    else:
        cb = spec.get("container_bits", 8)
        nb = (Kp // (cb // spec["bits"])) * (cb // 8)
    al = spec.get("row_alignment_bytes", 1)
    return -(-nb // al) * al


def n_scale_groups(K, spec):
    g = spec["group_size"]
    if spec.get("scale_count_rule", "CEIL_K_OVER_G") == "PADDED_K_OVER_G":
        return padded_k(K, spec) // g
    return -(-K // g)


def _pack_rows(u, spec):
    """u: uint64 [N, Kp] storage codes -> uint8 [N, nbytes_unaligned]."""
    bits = spec["bits"]
    N, Kp = u.shape
    if spec["mode"] == "BITSTREAM":
        sh = np.arange(bits, dtype=np.uint64)
        if spec["bit_order"] == "MSB_FIRST":
            sh = sh[::-1]
        bitarr = ((u[:, :, None] >> sh) & np.uint64(1)).astype(np.uint8).reshape(N, Kp * bits)
        return np.packbits(bitarr, axis=1, bitorder="little" if spec["bit_order"] == "LSB_FIRST" else "big")
    cb = spec.get("container_bits", 8)
    E = cb // bits
    perm = np.asarray(spec.get("perm") or list(range(E)), dtype=np.int64)
    shift = perm * bits if spec["bit_order"] == "LSB_FIRST" else cb - (perm + 1) * bits
    w = u.reshape(N, Kp // E, E) << shift.astype(np.uint64)
    word = np.bitwise_or.reduce(w, axis=2)
    dt = np.dtype(f"u{cb // 8}").newbyteorder("<" if spec.get("endianness", "LITTLE") == "LITTLE" else ">")
    return np.ascontiguousarray(word.astype(dt)).view(np.uint8).reshape(N, -1)


def _unpack_rows(b, Kp, spec):
    bits = spec["bits"]
    N = b.shape[0]
    if spec["mode"] == "BITSTREAM":
        bitarr = np.unpackbits(b, axis=1, bitorder="little" if spec["bit_order"] == "LSB_FIRST" else "big")
        bitarr = bitarr[:, :Kp * bits].reshape(N, Kp, bits).astype(np.uint64)
        sh = np.arange(bits, dtype=np.uint64)
        if spec["bit_order"] == "MSB_FIRST":
            sh = sh[::-1]
        return np.bitwise_or.reduce(bitarr << sh, axis=2)
    cb = spec.get("container_bits", 8)
    E = cb // bits
    nw = Kp // E
    dt = np.dtype(f"u{cb // 8}").newbyteorder("<" if spec.get("endianness", "LITTLE") == "LITTLE" else ">")
    word = np.ascontiguousarray(b[:, :nw * (cb // 8)]).view(dt).astype(np.uint64).reshape(N, nw, 1)
    perm = np.asarray(spec.get("perm") or list(range(E)), dtype=np.int64)
    shift = perm * bits if spec["bit_order"] == "LSB_FIRST" else cb - (perm + 1) * bits
    u = (word >> shift.astype(np.uint64)) & np.uint64((1 << bits) - 1)
    return u.reshape(N, Kp)


def pack_matrix(codes, spec):
    """codes: int [N, K] logical codes -> uint8 [N, row_bytes] (padded along K, rows aligned)."""
    validate_spec(spec)
    codes = np.asarray(codes)
    if codes.ndim != 2:
        raise ShapeError("codes must be 2-D [N, K]")
    N, K = codes.shape
    lo, hi = code_range(spec["bits"], spec["storage_encoding"])
    if codes.size and (codes.min() < lo or codes.max() > hi):
        raise CodeRangeError(f"codes outside [{lo}, {hi}]")
    Kp = padded_k(K, spec)
    full = np.full((N, Kp), spec.get("pad_code") or 0, dtype=np.int64)
    full[:, :K] = codes
    b = _pack_rows(to_storage(full, spec["bits"], spec["storage_encoding"]), spec)
    rb = row_bytes(Kp, spec)
    out = np.zeros((N, rb), dtype=np.uint8)
    out[:, :b.shape[1]] = b
    return out


def validate_layout(packed, scales, N, K, spec, zeros=None, base_alignment_bytes=None):
    """Check a packed weight buffer + scale metadata against the layout; raise a LayoutError subclass."""
    validate_spec(spec)
    packed = np.asarray(packed) if not isinstance(packed, np.ndarray) else packed
    if packed.dtype != np.uint8:
        raise DtypeError(f"packed buffer must be uint8, got {packed.dtype}")
    if base_alignment_bytes and packed.ctypes.data % base_alignment_bytes:
        raise AlignmentError(f"buffer base address not {base_alignment_bytes}-byte aligned")
    Kp = padded_k(K, spec)
    rb = row_bytes(Kp, spec)
    al = spec.get("row_alignment_bytes", 1)
    if packed.ndim == 2:
        if packed.shape[1] % al:
            raise AlignmentError(f"row stride {packed.shape[1]} B not a multiple of {al} B")
        if packed.shape != (N, rb):
            raise PackedLengthError(f"packed shape {packed.shape} != {(N, rb)}")
    elif packed.ndim == 1:
        if packed.size != N * rb:
            raise PackedLengthError(f"packed length {packed.size} != {N * rb}")
    else:
        raise ShapeError("packed must be 1-D or 2-D")
    G = n_scale_groups(K, spec)
    if scales is None or np.shape(scales) != (N, G):
        raise ScaleCountError(f"scales shape {None if scales is None else np.shape(scales)} != {(N, G)}")
    if zeros is not None and np.shape(zeros) != (N, G):
        raise ScaleCountError(f"zero-point shape {np.shape(zeros)} != {(N, G)}")
    return Kp, rb, G


def unpack_matrix(packed, N, K, spec, keep_padding=False):
    validate_spec(spec)
    Kp = padded_k(K, spec)
    rb = row_bytes(Kp, spec)
    packed = np.asarray(packed)
    if packed.dtype != np.uint8:
        raise DtypeError("packed buffer must be uint8")
    if packed.size != N * rb:
        raise PackedLengthError(f"packed length {packed.size} != {N * rb}")
    u = _unpack_rows(packed.reshape(N, rb), Kp, spec)
    q = from_storage(u, spec["bits"], spec["storage_encoding"])
    return q if keep_padding else q[:, :K]


def dequant_matrix(codes, scales, group_size, zeros=None):
    """w[n, k] = (q[n, k] - z[n, k // g]) * s[n, k // g], evaluated in float32 (exact for |q - z| <= 2^12
    and fp16 scales)."""
    codes = np.asarray(codes, dtype=np.int64)
    N, K = codes.shape
    gi = np.arange(K) // group_size
    s = np.asarray(scales, dtype=np.float32)[:, gi]
    z = 0 if zeros is None else np.asarray(zeros, dtype=np.int64)[:, gi]
    return ((codes - z).astype(np.float32) * s)
